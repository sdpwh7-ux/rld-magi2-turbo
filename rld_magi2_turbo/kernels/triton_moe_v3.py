"""SM120 row-quantized INT8 expert kernels and E2M1 microbenchmark controls."""
import triton
import triton.language as tl

WEIGHT_GAIN = 16.0
HIDDEN_GAIN = 48.0


@triton.jit
def _e2m1(v):
    """Map FP32 values to the nearest 4-bit E2M1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6)."""
    a = tl.abs(v)
    code = tl.where(
        a < 2.0,
        tl.extra.cuda.libdevice.rint(a * 2.0),
        tl.where(
            a < 4.0,
            tl.extra.cuda.libdevice.rint(a) + 2.0,
            tl.extra.cuda.libdevice.rint(a * 0.5) + 4.0,
        ),
    )
    code = tl.minimum(code, 7.0).to(tl.int32)
    return tl.where(v < 0.0, code | 8, code)


@triton.jit
def _nvfp4(v, ROWS: tl.constexpr, COLS: tl.constexpr):
    """Quantize v [ROWS, COLS] into packed E2M1 bytes [ROWS, COLS/2] and UE4M3 scales [ROWS, COLS/16]."""
    g = tl.reshape(v, (ROWS, COLS // 16, 16))
    scale = tl.maximum(tl.max(tl.abs(g), axis=2) / 6.0, 0.001953125).to(tl.float8e4nv)
    code = tl.reshape(_e2m1(g / scale.to(tl.float32)[:, :, None]), (ROWS, COLS // 2, 2))
    low, high = tl.split(code)
    return (low | (high << 4)).to(tl.uint8), scale


@triton.jit
def rotate_pack3_kernel(X, H16, Y, Sy, Ry, heads, rows, D: tl.constexpr, Q: tl.constexpr):
    """Y[h, s] = pack(X[s, h] @ H256) with one FP32 scale Ry[h, s] per row."""
    pid = tl.program_id(0)
    s = (pid // heads).to(tl.int64)
    h = pid % heads
    src = (s * heads + h) * D
    row = h.to(tl.int64) * rows + s
    idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    h16 = tl.load(H16 + idx)
    peak = 0.0
    for blk in tl.static_range(D // 256):
        v = tl.load(X + src + blk * 256 + idx).to(tl.float32)
        v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
        peak = tl.maximum(peak, tl.max(tl.reshape(tl.abs(v), (256,)), axis=0))
    if Q == 4:
        scale = tl.maximum(peak / 2688.0, 1e-20)
    else:
        scale = tl.maximum(peak / 127.0, 1e-20)
    tl.store(Ry + row, scale)
    for blk in tl.static_range(D // 256):
        v = tl.load(X + src + blk * 256 + idx).to(tl.float32)
        v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee") / scale
        if Q == 4:
            code, block = _nvfp4(tl.reshape(v, (1, 256)), 1, 256)
            tl.store(Y + row * (D // 2) + blk * 128 + tl.arange(0, 128)[None, :], code)
            tl.store(Sy + row * (D // 16) + blk * 16 + tl.arange(0, 16)[None, :], block)
        else:
            tl.store(Y + row * D + blk * 256 + idx, tl.extra.cuda.libdevice.rint(v).to(tl.int8))


@triton.jit
def unpack3_kernel(
    PK,
    SR,
    SC,
    LUT,
    Peak,
    H16,
    Off,
    Y,
    Sy,
    Ry,
    N: tl.constexpr,
    K: tl.constexpr,
    GS: tl.constexpr,
    Q: tl.constexpr,
    UNROTATE: tl.constexpr,
    GAIN: tl.constexpr,
):
    """Decode QTIP 2-bit codes directly to row-scaled INT8 (Q=6) or NVFP4 (Q=4)."""
    pid = tl.program_id(0)
    if tl.load(Off + pid // N) == tl.load(Off + pid // N + 1):
        return
    row = pid.to(tl.int64)
    blk = tl.program_id(1)
    j = blk * 64 + tl.arange(0, 64)
    codes = PK + row * (K // 4) + j
    cur = tl.load(codes).to(tl.int32)
    prev = tl.load(codes - 1, mask=j >= 1, other=0).to(tl.int32)
    even, odd, prev_odd = cur & 0xF, (cur >> 4) & 0xF, (prev >> 4) & 0xF
    e0 = ((prev & 0x3) << 8) | (prev_odd << 4) | even
    e1 = ((prev_odd & 0x3) << 8) | (even << 4) | odd
    first = tl.join(tl.load(LUT + e0 * 2), tl.load(LUT + e1 * 2))
    second = tl.join(tl.load(LUT + e0 * 2 + 1), tl.load(LUT + e1 * 2 + 1))
    v = tl.join(first, second)
    sr = tl.load(SR + row * (K // GS) + (j * 4) // GS).to(tl.float32)
    v = tl.reshape(v * sr[:, None, None], (16, 16))
    if UNROTATE:
        h16 = tl.load(H16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
        v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
    if Q == 4:
        code, block = _nvfp4(tl.reshape(v * GAIN, (1, 256)), 1, 256)
        tl.store(Y + row * (K // 2) + blk * 128 + tl.arange(0, 128)[None, :], code)
        tl.store(Sy + row * (K // 16) + blk * 16 + tl.arange(0, 16)[None, :], block)
    else:
        groups = tl.load(SR + row * (K // GS) + tl.arange(0, K // GS)).to(tl.float32)
        scale = tl.maximum(tl.max(groups, axis=0) * tl.load(Peak) / 127.0, 1e-20)
        if blk == 0:
            tl.store(Ry + row, scale * tl.load(SC + row).to(tl.float32))
        idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        tl.store(Y + row * K + blk * 256 + idx, tl.extra.cuda.libdevice.rint(v / scale).to(tl.int8))


@triton.jit
def moe_up3_kernel(
    X,
    Sx,
    Rx,
    Tok,
    W,
    Sw,
    Rw,
    Tiles,
    Y,
    Sy,
    row0,
    expert0,
    D: tl.constexpr,
    F: tl.constexpr,
    Q: tl.constexpr,
    BM: tl.constexpr,
    GAIN: tl.constexpr,
    GAIN_Y: tl.constexpr,
):
    """Fused gate+up GEMM + SwiGLU7 for int8r (Q=6, full-row INT32) and nvfp4 (Q=4, e2m1)."""
    pid = tl.program_id(0)
    blocks = F // 64
    tile, blk = pid // blocks, pid % blocks
    start, end = tl.load(Tiles + tile * 3), tl.load(Tiles + tile * 3 + 1)
    if start >= end:
        return
    expert = (tl.load(Tiles + tile * 3 + 2) - expert0).to(tl.int64)
    row = start + tl.arange(0, BM)
    live = row < end
    tok = tl.load(Tok + row, mask=live, other=0).to(tl.int64)
    k = tl.arange(0, 64)
    gate_row = expert * (2 * F) + blk * 64 + k
    up_row = gate_row + F
    if Q == 4:
        gate, up = tl.zeros((BM, 64), tl.float32), tl.zeros((BM, 64), tl.float32)
        byte, group = tl.arange(0, 32)[None, :], tl.arange(0, 4)[None, :]
        for t in range(0, D // 64):
            a = tl.load(X + tok[:, None] * (D // 2) + t * 32 + byte)
            sa = tl.load(Sx + tok[:, None] * (D // 16) + t * 4 + group)
            g = tl.load(W + gate_row[:, None] * (D // 2) + t * 32 + byte)
            gate = tl.dot_scaled(
                a, sa, "e2m1", tl.trans(g), tl.load(Sw + gate_row[:, None] * (D // 16) + t * 4 + group), "e2m1", gate
            )
            u = tl.load(W + up_row[:, None] * (D // 2) + t * 32 + byte)
            up = tl.dot_scaled(
                a, sa, "e2m1", tl.trans(u), tl.load(Sw + up_row[:, None] * (D // 16) + t * 4 + group), "e2m1", up
            )
    else:
        gate_i, up_i = tl.zeros((BM, 64), tl.int32), tl.zeros((BM, 64), tl.int32)
        for t in range(0, D // 64):
            a = tl.load(X + tok[:, None] * D + t * 64 + k[None, :])
            gate_i = tl.dot(a, tl.trans(tl.load(W + gate_row[:, None] * D + t * 64 + k[None, :])), gate_i, out_dtype=tl.int32)
            up_i = tl.dot(a, tl.trans(tl.load(W + up_row[:, None] * D + t * 64 + k[None, :])), up_i, out_dtype=tl.int32)
        gate, up = gate_i.to(tl.float32), up_i.to(tl.float32)
    rx = tl.load(Rx + tok)[:, None] / GAIN
    gate = gate * (rx * tl.load(Rw + gate_row)[None, :])
    up = up * (rx * tl.load(Rw + up_row)[None, :])
    gate = tl.minimum(gate.to(tl.bfloat16).to(tl.float32), 7.0)
    up = tl.clamp(up.to(tl.bfloat16).to(tl.float32), -7.0, 7.0)
    v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    dst = (row - row0).to(tl.int64)
    if Q == 4:
        code, block = _nvfp4(v * GAIN_Y, BM, 64)
        tl.store(Y + dst[:, None] * (F // 2) + blk * 32 + tl.arange(0, 32)[None, :], code, mask=live[:, None])
        tl.store(Sy + dst[:, None] * (F // 16) + blk * 4 + tl.arange(0, 4)[None, :], block, mask=live[:, None])
    else:
        scale = tl.maximum(tl.max(tl.abs(v), axis=1) / 127.0, 1e-20)
        tl.store(Sy + dst * blocks + blk, scale, mask=live)
        tl.store(
            Y + dst[:, None] * F + blk * 64 + k[None, :],
            tl.extra.cuda.libdevice.rint(v / scale[:, None]).to(tl.int8),
            mask=live[:, None],
        )


@triton.jit
def moe_down3_kernel(
    X,
    Sx,
    W,
    Sw,
    Rw,
    Tiles,
    Y,
    row0,
    expert0,
    F: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GAIN: tl.constexpr,
):
    """NVFP4 expert down-projection GEMM writing BF16 outputs."""
    pid = tl.program_id(0)
    blocks = D // BN
    tile, blk = pid // blocks, pid % blocks
    start, end = tl.load(Tiles + tile * 3), tl.load(Tiles + tile * 3 + 1)
    if start >= end:
        return
    expert = (tl.load(Tiles + tile * 3 + 2) - expert0).to(tl.int64)
    row = start + tl.arange(0, BM)
    live = row < end
    src = tl.where(live, row - row0, 0).to(tl.int64)
    n = blk * BN + tl.arange(0, BN)
    w_row = expert * D + n
    byte, group = tl.arange(0, 32)[None, :], tl.arange(0, 4)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, F // 64):
        a = tl.load(X + src[:, None] * (F // 2) + t * 32 + byte)
        sa = tl.load(Sx + src[:, None] * (F // 16) + t * 4 + group)
        b = tl.load(W + w_row[:, None] * (F // 2) + t * 32 + byte)
        sb = tl.load(Sw + w_row[:, None] * (F // 16) + t * 4 + group)
        acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
    acc = acc * (tl.load(Rw + w_row) / GAIN)[None, :]
    tl.store(Y + row.to(tl.int64)[:, None] * D + n[None, :], acc.to(tl.bfloat16), mask=live[:, None])
