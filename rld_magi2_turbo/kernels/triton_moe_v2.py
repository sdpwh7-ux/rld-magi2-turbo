"""Zero-sync grouped MoE and routing Triton kernels for MAGI-2 (target: SM 12.0).

Operand format ``Q``:
  0 = BF16 inputs, FP32 accumulation
  1 = FP16 inputs, FP16 inner accumulation per 64-col group, FP32 outer accumulation
  2 = FP8 E4M3 inputs, FP16 inner accumulation, FP32 outer accumulation
  3 = INT8 inputs, INT32 inner accumulation per 64-col group, FP32 outer accumulation
"""
import triton
import triton.language as tl


@triton.jit
def _peak(Q: tl.constexpr):
    if Q == 3:
        return 127.0
    else:
        return 30.0


@triton.jit
def _pack(x, Q: tl.constexpr):
    if Q == 1:
        return x.to(tl.float16)
    elif Q == 2:
        return x.to(tl.float8e4nv)
    else:
        return tl.extra.cuda.libdevice.rint(x).to(tl.int8)


@triton.jit
def _product(a, b, Q: tl.constexpr):
    if Q == 3:
        return tl.dot(a, tl.trans(b), out_dtype=tl.int32).to(tl.float32)
    else:
        return tl.dot(a, tl.trans(b), out_dtype=tl.float16).to(tl.float32)


@triton.jit
def rotate_pack_kernel(X, H16, Y, Sy, heads, rows, D: tl.constexpr, Q: tl.constexpr):
    """Y[h, s] = pack(X[s, h] @ H256): head-major ConvRot transform, once per token and head."""
    pid = tl.program_id(0)
    s = (pid // heads).to(tl.int64)
    h = pid % heads
    blk = tl.program_id(1)
    idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    v = tl.load(X + (s * heads + h) * D + blk * 256 + idx).to(tl.float32)
    h16 = tl.load(H16 + idx)
    v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
    row = h.to(tl.int64) * rows + s
    if Q == 0:
        tl.store(Y + row * D + blk * 256 + idx, v.to(tl.bfloat16))
    else:
        g = tl.reshape(v, (4, 64))
        scale = tl.maximum(tl.max(tl.abs(g), axis=1) / _peak(Q), 1e-20)
        tl.store(Sy + row * (D // 64) + blk * 4 + tl.arange(0, 4), scale)
        cols = tl.arange(0, 4)[:, None] * 64 + tl.arange(0, 64)[None, :]
        tl.store(Y + row * D + blk * 256 + cols, _pack(g / scale[:, None], Q))


@triton.jit
def unpack_qtip_kernel(
    PK,
    SR,
    SC,
    LUT,
    H16,
    Off,
    Y,
    Sy,
    N: tl.constexpr,
    K: tl.constexpr,
    GS: tl.constexpr,
    Q: tl.constexpr,
    UNROTATE: tl.constexpr,
):
    """Decode QTIP 2-bit trellis codes to BF16/FP16/FP8/INT8; skips idle experts (Off[e] == Off[e+1])."""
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
    v = tl.reshape(v * (sr * tl.load(SC + row).to(tl.float32))[:, None, None], (16, 16))
    if UNROTATE:
        h16 = tl.load(H16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
        v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
    g = tl.reshape(v, (4, 64))
    cols = tl.arange(0, 4)[:, None] * 64 + tl.arange(0, 64)[None, :]
    if Q == 0:
        tl.store(Y + row * K + blk * 256 + cols, g.to(tl.bfloat16))
    else:
        scale = tl.maximum(tl.max(tl.abs(g), axis=1) / _peak(Q), 1e-20)
        tl.store(Sy + row * (K // 64) + blk * 4 + tl.arange(0, 4), scale)
        tl.store(Y + row * K + blk * 256 + cols, _pack(g / scale[:, None], Q))


@triton.jit
def moe_up_kernel(
    X,
    Sx,
    Tok,
    W,
    Sw,
    Tiles,
    Y,
    Sy,
    row0,
    expert0,
    D: tl.constexpr,
    F: tl.constexpr,
    Q: tl.constexpr,
    BM: tl.constexpr,
):
    """Fused gate+up GEMM with epilogue SwiGLU7 and requantization; no [rows, 2F] intermediate."""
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
    gate, up = tl.zeros((BM, 64), tl.float32), tl.zeros((BM, 64), tl.float32)
    for t in range(0, D // 64):
        a = tl.load(X + tok[:, None] * D + t * 64 + k[None, :], mask=live[:, None])
        if Q == 0:
            gate = tl.dot(a, tl.trans(tl.load(W + gate_row[:, None] * D + t * 64 + k[None, :])), gate)
            up = tl.dot(a, tl.trans(tl.load(W + up_row[:, None] * D + t * 64 + k[None, :])), up)
        else:
            sa = tl.load(Sx + tok * (D // 64) + t, mask=live, other=0.0)
            g = tl.load(W + gate_row[:, None] * D + t * 64 + k[None, :])
            gate += _product(a, g, Q) * (sa[:, None] * tl.load(Sw + gate_row * (D // 64) + t)[None, :])
            u = tl.load(W + up_row[:, None] * D + t * 64 + k[None, :])
            up += _product(a, u, Q) * (sa[:, None] * tl.load(Sw + up_row * (D // 64) + t)[None, :])
    gate = tl.minimum(gate.to(tl.bfloat16).to(tl.float32), 7.0)
    up = tl.clamp(up.to(tl.bfloat16).to(tl.float32), -7.0, 7.0)
    v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    dst = (row - row0).to(tl.int64)
    if Q == 0:
        tl.store(Y + dst[:, None] * F + blk * 64 + k[None, :], v.to(tl.bfloat16), mask=live[:, None])
    else:
        scale = tl.maximum(tl.max(tl.abs(v), axis=1) / _peak(Q), 1e-20)
        tl.store(Sy + dst * blocks + blk, scale, mask=live)
        tl.store(Y + dst[:, None] * F + blk * 64 + k[None, :], _pack(v / scale[:, None], Q), mask=live[:, None])


@triton.jit
def moe_down_kernel(
    X,
    Sx,
    W,
    Sw,
    Tiles,
    Y,
    row0,
    expert0,
    F: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Grouped expert down-projection GEMM writing BF16 outputs."""
    pid = tl.program_id(0)
    blocks = D // BN
    tile, blk = pid // blocks, pid % blocks
    start, end = tl.load(Tiles + tile * 3), tl.load(Tiles + tile * 3 + 1)
    if start >= end:
        return
    expert = (tl.load(Tiles + tile * 3 + 2) - expert0).to(tl.int64)
    row = start + tl.arange(0, BM)
    live = row < end
    src = (row - row0).to(tl.int64)
    n = blk * BN + tl.arange(0, BN)
    w_row = expert * D + n
    k = tl.arange(0, 64)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(0, F // 64):
        a = tl.load(X + src[:, None] * F + t * 64 + k[None, :], mask=live[:, None])
        b = tl.load(W + w_row[:, None] * F + t * 64 + k[None, :])
        if Q == 0:
            acc = tl.dot(a, tl.trans(b), acc)
        else:
            sa = tl.load(Sx + src * (F // 64) + t, mask=live, other=0.0)
            sb = tl.load(Sw + w_row * (F // 64) + t)
            acc += _product(a, b, Q) * (sa[:, None] * sb[None, :])
    tl.store(Y + row.to(tl.int64)[:, None] * D + n[None, :], acc.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def route_topk_kernel(
    Logits,
    Bias,
    Probs,
    Ids,
    row0,
    rows_in,
    rows_out,
    scale,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    KB: tl.constexpr,
):
    """Fused sigmoid + expert bias + top-k selection + L1 normalization."""
    pid = tl.program_id(0)
    h, s = pid // rows_in, pid % rows_in
    e = tl.arange(0, E)
    p = tl.sigmoid(tl.load(Logits + pid.to(tl.int64) * E + e))
    left = p + tl.load(Bias + h * E + e)
    slot = tl.arange(0, KB)
    best, ids = tl.zeros((KB,), tl.float32), tl.zeros((KB,), tl.int32)
    for i in tl.static_range(TOPK):
        at = tl.argmax(left, axis=0)
        best = tl.where(slot == i, tl.sum(tl.where(e == at, p, 0.0), axis=0), best)
        ids = tl.where(slot == i, at, ids)
        left = tl.where(e == at, -1e30, left)
    best = best / tl.maximum(tl.sum(best, axis=0), 1e-12) * scale
    dst = (h.to(tl.int64) * rows_out + row0 + s) * TOPK + slot
    tl.store(Probs + dst, best, mask=slot < TOPK)
    tl.store(Ids + dst, ids.to(tl.int64), mask=slot < TOPK)


@triton.jit
def split_linear_kernel(
    X,
    W,
    Bias,
    Y,
    rows,
    C: tl.constexpr,
    N: tl.constexpr,
    NB: tl.constexpr,
    NORM: tl.constexpr,
    eps: tl.constexpr,
    BM: tl.constexpr,
):
    """High-precision FP32 linear of BF16 rows via two-BF16 weight splitting on BF16 tensor cores."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    live = r < rows
    n, k = tl.arange(0, 2 * NB), tl.arange(0, 64)
    acc, square = tl.zeros((BM, 2 * NB), tl.float32), tl.zeros((BM,), tl.float32)
    for t in range(0, C // 64):
        a = tl.load(X + r.to(tl.int64)[:, None] * C + t * 64 + k[None, :], mask=live[:, None], other=0.0)
        b = tl.load(W + n[:, None] * C + t * 64 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
        if NORM:
            f = a.to(tl.float32)
            square += tl.sum(f * f, axis=1)
    y = tl.sum(tl.reshape(acc, (BM, 2, NB)), axis=1)
    c = tl.arange(0, NB)
    if NORM:
        y = y * tl.rsqrt(square / C + eps)[:, None] + tl.load(Bias + c, mask=c < N, other=0.0)[None, :]
    tl.store(Y + r.to(tl.int64)[:, None] * N + c[None, :], y, mask=live[:, None] & (c[None, :] < N))
