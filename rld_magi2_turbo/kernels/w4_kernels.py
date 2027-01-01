"""SM120 QTIP unpack and interleaved gate/up kernels. Routing remains FP32."""
import triton
import triton.language as tl


@triton.jit
def _trellis(PK, LUT, row, j, KQ: tl.constexpr):
    """Four weights per code byte of a 2-bit QTIP row; same state machine as unpack3_kernel."""
    codes = PK + row * KQ + j
    cur = tl.load(codes).to(tl.int32)
    prev = tl.load(codes - 1, mask=j >= 1, other=0).to(tl.int32)
    even, odd, prev_odd = cur & 0xF, (cur >> 4) & 0xF, (prev >> 4) & 0xF
    e0 = ((prev & 0x3) << 8) | (prev_odd << 4) | even
    e1 = ((prev_odd & 0x3) << 8) | (even << 4) | odd
    first = tl.join(tl.load(LUT + e0 * 2), tl.load(LUT + e1 * 2))
    second = tl.join(tl.load(LUT + e0 * 2 + 1), tl.load(LUT + e1 * 2 + 1))
    return tl.join(first, second)


@triton.jit
def unpack4_up_kernel(PK, SR, SC, LUT, Peak, Off, Y, Ry, N: tl.constexpr, K: tl.constexpr, GS: tl.constexpr,
                      ROWS: tl.constexpr, MERGE: tl.constexpr):
    """QTIP -> INT8 with one scale per row, ROWS rows per CTA. MERGE: gate row 64b+i goes to 128b+i, up row to 128b+64+i."""
    pid = tl.program_id(0)
    expert = pid // (N // ROWS)
    if tl.load(Off + expert) == tl.load(Off + expert + 1):
        return
    lo = pid % (N // ROWS) * ROWS
    peak = tl.load(Peak)
    base = expert.to(tl.int64) * N
    for i in tl.range(0, ROWS):
        r = lo + i
        row = base + r
        groups = tl.load(SR + row * (K // GS) + tl.arange(0, K // GS)).to(tl.float32)
        scale = tl.maximum(tl.max(groups, axis=0) * peak / 127.0, 1e-20)
        if MERGE:
            half = r // (N // 2)
            q = r % (N // 2)
            dst = base + q // 64 * 128 + half * 64 + q % 64
        else:
            dst = row
        tl.store(Ry + dst, scale * tl.load(SC + row).to(tl.float32))
        j = tl.arange(0, K // 4)
        v = _trellis(PK, LUT, row, j, K // 4)
        sr = tl.load(SR + row * (K // GS) + (j * 4) // GS).to(tl.float32)
        v = tl.reshape(v * sr[:, None, None], (K,))
        tl.store(Y + dst * K + tl.arange(0, K), tl.extra.cuda.libdevice.rint(v / scale).to(tl.int8))


@triton.jit
def unpack4_down_kernel(PK, SR, SC, LUT, H16, Off, Y, Sy, N: tl.constexpr, K: tl.constexpr, GS: tl.constexpr,
                        ROWS: tl.constexpr):
    """QTIP -> un-rotated INT8 with one scale per 64 columns, ROWS whole rows per CTA (today: 256 weights per CTA)."""
    pid = tl.program_id(0)
    expert = pid // (N // ROWS)
    if tl.load(Off + expert) == tl.load(Off + expert + 1):
        return
    base = expert.to(tl.int64) * N + pid % (N // ROWS) * ROWS
    idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    cols = tl.arange(0, 4)[:, None] * 64 + tl.arange(0, 64)[None, :]
    h16 = tl.load(H16 + idx)
    for i in tl.range(0, ROWS * (K // 256)):
        row, blk = base + i // (K // 256), i % (K // 256)
        j = blk * 64 + tl.arange(0, 64)
        v = _trellis(PK, LUT, row, j, K // 4)
        sr = tl.load(SR + row * (K // GS) + (j * 4) // GS).to(tl.float32)
        v = tl.reshape(v * (sr * tl.load(SC + row).to(tl.float32))[:, None, None], (16, 16))
        v = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
        g = tl.reshape(v, (4, 64))
        scale = tl.maximum(tl.max(tl.abs(g), axis=1) / 127.0, 1e-20)
        tl.store(Sy + row * (K // 64) + blk * 4 + tl.arange(0, 4), scale)
        tl.store(Y + row * K + blk * 256 + cols, tl.extra.cuda.libdevice.rint(g / scale[:, None]).to(tl.int8))


@triton.jit
def moe_up4_kernel(X, Rx, Tok, W, Rw, Tiles, Y, Sy, row0, expert0, tiles, D: tl.constexpr, F: tl.constexpr,
                   BM: tl.constexpr, KB: tl.constexpr, GROUP: tl.constexpr):
    """Gate|up matmul on a merged bank + SwiGLU7 + requantization. Same integers as moe_up3_kernel (Q=6)."""
    pid = tl.program_id(0)
    blocks = F // 64
    tile = pid // (blocks * GROUP) * GROUP + pid % GROUP
    blk = pid // GROUP % blocks
    if tile >= tiles:
        return
    start, end = tl.load(Tiles + tile * 3), tl.load(Tiles + tile * 3 + 1)
    if start >= end:
        return
    expert = (tl.load(Tiles + tile * 3 + 2) - expert0).to(tl.int64)
    row = start + tl.arange(0, BM)
    live = row < end
    tok = tl.load(Tok + row, mask=live, other=0).to(tl.int64)
    k = tl.arange(0, KB)
    w_row = expert * (2 * F) + blk * 128 + tl.arange(0, 128)
    acc = tl.zeros((BM, 128), tl.int32)
    for t in range(0, D // KB):
        a = tl.load(X + tok[:, None] * D + t * KB + k[None, :])
        acc = tl.dot(a, tl.trans(tl.load(W + w_row[:, None] * D + t * KB + k[None, :])), acc, out_dtype=tl.int32)
    y = acc.to(tl.float32) * (tl.load(Rx + tok)[:, None] * tl.load(Rw + w_row)[None, :])
    y = tl.permute(tl.reshape(y.to(tl.bfloat16).to(tl.float32), (BM, 2, 64)), (0, 2, 1))
    gate, up = tl.split(y)
    gate, up = tl.minimum(gate, 7.0), tl.clamp(up, -7.0, 7.0)
    v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    dst = (row - row0).to(tl.int64)
    scale = tl.maximum(tl.max(tl.abs(v), axis=1) / 127.0, 1e-20)
    tl.store(Sy + dst * blocks + blk, scale, mask=live)
    tl.store(Y + dst[:, None] * F + blk * 64 + tl.arange(0, 64)[None, :],
             tl.extra.cuda.libdevice.rint(v / scale[:, None]).to(tl.int8), mask=live[:, None])
