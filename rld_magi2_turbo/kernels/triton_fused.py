"""Fused elementwise and structural Triton kernels for MAGI-2 (target: NVIDIA Blackwell SM 12.0).

Includes:
  - rms_norm_kernel: single-pass BF16/FP32 RMSNorm
  - mhc_mix4_kernel / mhc_post4_kernel / sinkhorn4_kernel: 4-stream manifold HyperConnection
  - norm_rope_kernel / gate_perm_kernel: fused RMSNorm + RoPE + modality permute & attention gate
  - swiglu7_rotate_kernel: clamped SwiGLU7 + 256-wide Hadamard (H16 kron H16) ConvRot
  - head_reduce_kernel: gather-based expert reduction without atomics or FP32 buffers

Row indices are promoted to int64 prior to multiplication so 720p/1080p states (>100k x 24,576)
never overflow 32-bit offsets.
"""
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(
    X,
    W,
    Y,
    C: tl.constexpr,
    eps: tl.constexpr,
    HAS_W: tl.constexpr,
    OUT_FP32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, C, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(X + row * C + cols, mask=cols < C, other=0.0).to(tl.float32)
        acc += x * x
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / C + eps)
    for off in range(0, C, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < C
        y = tl.load(X + row * C + cols, mask=mask, other=0.0).to(tl.float32) * rstd
        if HAS_W:
            y = y * tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        if OUT_FP32:
            tl.store(Y + row * C + cols, y, mask=mask)
        else:
            tl.store(Y + row * C + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def mhc_post4_kernel(S, Out, Hpost, Hres, Dst, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    base = row * (4 * C) + c
    s0 = tl.load(S + base, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(S + base + C, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(S + base + 2 * C, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(S + base + 3 * C, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(Out + row * C + c, mask=mask, other=0.0).to(tl.float32)
    for i in tl.static_range(4):
        r0 = tl.load(Hres + row * 16 + i * 4 + 0).to(tl.float32)
        r1 = tl.load(Hres + row * 16 + i * 4 + 1).to(tl.float32)
        r2 = tl.load(Hres + row * 16 + i * 4 + 2).to(tl.float32)
        r3 = tl.load(Hres + row * 16 + i * 4 + 3).to(tl.float32)
        hp = tl.load(Hpost + row * 4 + i).to(tl.float32)
        v = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + hp * o
        tl.store(Dst + base + i * C, v.to(tl.bfloat16), mask=mask)


@triton.jit
def mhc_mix4_kernel(S, Pre, Out, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    base = row * (4 * C) + c
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(4):
        w = tl.sigmoid(tl.load(Pre + row * 4 + i).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        acc += w * tl.load(S + base + i * C, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + row * C + c, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def sinkhorn4_kernel(L, Out, count, ITERS: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    """Softmax over last axis followed by ITERS column/row Sinkhorn normalizations of 4x4 matrices."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = rows[:, None] < count
    idx = rows[:, None] * 16 + tl.arange(0, 16)[None, :]
    m = tl.reshape(tl.load(L + idx, mask=mask, other=0.0), (BLOCK, 4, 4))
    m = tl.exp(m - tl.max(m, axis=2, keep_dims=True))
    m = m / tl.sum(m, axis=2, keep_dims=True) + EPS
    for _ in range(0, ITERS):
        m = m / (tl.sum(m, axis=1, keep_dims=True) + EPS)
        m = m / (tl.sum(m, axis=2, keep_dims=True) + EPS)
    tl.store(Out + idx, tl.reshape(m, (BLOCK, 16)).to(tl.bfloat16), mask=mask)


@triton.jit
def norm_rope_kernel(
    Src,
    W,
    Rope,
    Idx,
    Dst,
    stride,
    b0,
    b1,
    H: tl.constexpr,
    HALF: tl.constexpr,
    eps: tl.constexpr,
    MULTI: tl.constexpr,
    HB: tl.constexpr,
):
    """Dst[r, h] = rope(rms_norm(Src[Idx[r], h]) * W[modality], Rope[r]) in a single pass."""
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    c = tl.arange(0, HALF)
    D = 2 * HALF
    src = tl.load(Idx + r).to(tl.int64)
    base = src * stride + h[:, None] * D + c[None, :]
    a = tl.load(Src + base).to(tl.float32)
    b = tl.load(Src + base + HALF).to(tl.float32)
    ms = (tl.sum(a * a, axis=1, keep_dims=True) + tl.sum(b * b, axis=1, keep_dims=True)) / D
    rstd = tl.rsqrt(ms + eps)
    m = src * 0
    if MULTI:
        m = (src >= b0).to(tl.int64) + (src >= b1).to(tl.int64)
    a = a * rstd * tl.load(W + m * D + c)[None, :]
    b = b * rstd * tl.load(W + m * D + HALF + c)[None, :]
    sin = tl.load(Rope + r * D + c)[None, :]
    cos = tl.load(Rope + r * D + HALF + c)[None, :]
    out = r * (H * D) + h[:, None] * D + c[None, :]
    tl.store(Dst + out, (a * cos - b * sin).to(tl.bfloat16))
    tl.store(Dst + out + HALF, (b * cos + a * sin).to(tl.bfloat16))


@triton.jit
def gate_perm_kernel(Att, Gate, Idx, Dst, H: tl.constexpr, D: tl.constexpr, HB: tl.constexpr):
    """Dst[r, h] = Att[Idx[r], h] * Gate[r, h]."""
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    c = tl.arange(0, D)
    src = tl.load(Idx + r).to(tl.int64)
    g = tl.load(Gate + r * H + h)[:, None]
    off = h[:, None] * D + c[None, :]
    v = tl.load(Att + src * (H * D) + off).to(tl.float32)
    tl.store(Dst + r * (H * D) + off, (v * g).to(tl.bfloat16))


@triton.jit
def swiglu7_rotate_kernel(Pairs, H16, Out, D: tl.constexpr):
    """Clamped SwiGLU7 fused with 256-wide ConvRot (H256 = H16 kron H16)."""
    pid = tl.program_id(0)
    row = (pid // (D // 256)).to(tl.int64)
    blk = pid % (D // 256)
    idx = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    src = row * (2 * D) + blk * 256 + idx
    gate = tl.minimum(tl.load(Pairs + src).to(tl.float32), 7.0)
    up = tl.clamp(tl.load(Pairs + src + D).to(tl.float32), -7.0, 7.0)
    v = (gate * tl.sigmoid(1.702 * gate) * (up + 1.0)).to(tl.bfloat16).to(tl.float32)
    h16 = tl.load(H16 + idx)
    rot = tl.dot(tl.dot(h16, v, input_precision="ieee"), h16, input_precision="ieee")
    tl.store(Out + row * D + blk * 256 + idx, rot.to(tl.bfloat16))


@triton.jit
def head_reduce_kernel(Rows, Weights, Inv, Out, head, LH: tl.constexpr, TOPK: tl.constexpr, D: tl.constexpr):
    """Out[t, head] = sum_k Weights[Inv[t, k]] * Rows[Inv[t, k]] via deterministic gather."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    for k in tl.static_range(TOPK):
        row = tl.load(Inv + t * TOPK + k).to(tl.int64)
        w = tl.load(Weights + row)
        acc += tl.load(Rows + row * D + c).to(tl.float32) * w
    tl.store(Out + (t * LH + head) * D + c, acc.to(tl.bfloat16))
