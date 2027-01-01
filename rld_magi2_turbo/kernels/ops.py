"""Runtime operator dispatch, resident non-MoE VRAM budgeting, and optional residual skip.

Every switch is read dynamically at call time so variants can be A/B tested within one warm process
without reloading weights. When all switches are disabled (``RLD_MAGI2_FUSED=0``), every hook
delegates bit-identically to the upstream operator.

Environment switches:
  RLD_MAGI2_FUSED=1            Enable fused mHC / Sinkhorn / RMSNorm / RoPE / gate / SwiGLU+ConvRot / HeadReduce
  RLD_MAGI2_NONMOE_VRAM=1      Keep non-expert dense layers resident in VRAM inside ``vram_cache_gb``
  RLD_MAGI2_PERSIST_CACHE=0    Persist resident non-MoE cache across clips in the same process
  RLD_MAGI2_SKIP_STEPS=auto    0-based steps eligible for Safe Skip (6-step); auto = index 3
  RLD_MAGI2_SKIP_POLICY=gate   gate (drift-gated) | force
  RLD_MAGI2_SKIP_THR_V / _A    Drift thresholds for video (0.16) / audio (0.35)
  RLD_MAGI2_SKIP_STORE=auto    auto | gpu | cpu
"""
from __future__ import annotations

import os
from functools import lru_cache

import torch
from torch import Tensor

try:
    from . import triton_fused as K
except (ImportError, OSError, RuntimeError):
    K = None

GIB = 1024**3
SAFE_SKIP_MODE = "Safe Skip (6-step)"
SAFE_AUDIO_LIMIT = 0.35
ALLOW_CPU_KERNELS = False
FP8 = torch.float8_e4m3fn  # storage dtype for MoE scale factors
_FAILED: set[tuple[str, str]] = set()
_TOLD: set[str] = set()


def flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "off", "false", "")


def tell_once(text: str) -> None:
    if text not in _TOLD:
        _TOLD.add(text)
        print(f"[rld-magi2-turbo] {text}", flush=True)


def _ready(t: Tensor, name: str) -> bool:
    if K is None or not flag("RLD_MAGI2_FUSED") or (str(t.device), name) in _FAILED:
        return False
    if ALLOW_CPU_KERNELS:
        return True
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] >= 8


def _launch(name: str, grid: tuple, device: torch.device, *args, _module=None, **kw) -> bool:
    try:
        kernel = getattr(_module or K, name)[grid]
        if device.type == "cuda":
            with torch.cuda.device(device):
                kernel(*args, **kw)
        else:
            kernel(*args, **kw)
        return True
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _FAILED.add((str(device), name))
        tell_once(f"{name} unavailable on {device}; falling back to baseline: {exc}")
        return False


# ---------------------------------------------------------------------------
# 1. Fused elementwise and structural operators
# ---------------------------------------------------------------------------

NORM_ROWS = 8192
ROUTE_ROWS = 16384


def rms_norm_2d(x: Tensor, weight: Tensor | None, eps: float, out: Tensor) -> bool:
    if not (
        _ready(x, "rms_norm_kernel")
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.numel()
        and x.is_contiguous()
        and out.is_contiguous()
        and out.shape == x.shape
        and out.dtype in (torch.bfloat16, torch.float32)
    ):
        return False
    c = x.shape[1]
    block = 4096 if c >= 4096 else 2048 if c >= 2048 else 1024
    return _launch(
        "rms_norm_kernel",
        (x.shape[0],),
        x.device,
        x,
        x if weight is None else weight,
        out,
        C=c,
        eps=float(eps),
        HAS_W=weight is not None,
        OUT_FP32=out.dtype == torch.float32,
        BLOCK=block,
        num_warps=8,
    )


def norm_forward(original, self, x: Tensor, sizes) -> Tensor:
    dtype = self.out_dtype or x.dtype
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not _ready(x, "rms_norm_kernel"):
        return original(self, x, sizes)
    out = torch.empty_like(x, dtype=dtype)
    weight = self.weight.view(self.num_modality, -1)
    parts = [x.shape[0]] if self.num_modality == 1 else list(sizes)
    start = 0
    for m, n in enumerate(parts):
        if n and not rms_norm_2d(x[start : start + n], weight[m], self.eps, out[start : start + n]):
            return original(self, x, sizes)
        start += n
    return out


def sinkhorn(logits: Tensor, iters: int, eps: float, out: Tensor) -> bool:
    if not (
        _ready(logits, "sinkhorn4_kernel")
        and logits.shape[1:] == (4, 4)
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and out.is_contiguous()
        and out.dtype == torch.bfloat16
    ):
        return False
    n = logits.shape[0]
    return _launch(
        "sinkhorn4_kernel",
        (-(-n // 64),),
        logits.device,
        logits,
        out,
        n,
        ITERS=int(iters),
        EPS=float(eps),
        BLOCK=64,
        num_warps=4,
    )


def hyper_pre(original, self, s: Tensor, ctx, **kw):
    if not (
        self.n == 4
        and s.ndim == 3
        and s.dtype == torch.bfloat16
        and s.is_contiguous()
        and s.device == self.bias.device
        and s.shape[0]
        and all(_ready(s, k) for k in ("rms_norm_kernel", "sinkhorn4_kernel", "mhc_mix4_kernel"))
    ):
        return original(self, s, ctx, **kw)
    rows, n, c = s.shape
    sizes = list(ctx.sizes)
    pre = s.new_empty(rows, n, dtype=torch.float32)
    logits = s.new_empty(rows, n, n, dtype=torch.float32)
    h_post = s.new_empty(rows, n)
    from . import moe_runtime as v2

    direct = v2.grouped_split_linear(self.proj, s.view(rows, n * c), sizes, self.bias, 1e-6)
    if direct is not None:
        a, b, r = direct.split([n, n, n * n], dim=-1)
        pre.copy_(a)
        h_post.copy_(2 * torch.sigmoid(b))
        logits.copy_(r.view(rows, n, n))
        sizes = []
    del direct
    wide = s.new_empty(min(NORM_ROWS, rows) if sizes else 0, n * c, dtype=torch.float32)
    start = 0
    for m, size in enumerate(sizes):
        for lo in range(start, start + size, NORM_ROWS):
            hi = min(lo + NORM_ROWS, start + size)
            x = wide[: hi - lo]
            if not rms_norm_2d(s[lo:hi].view(hi - lo, n * c), None, 1e-6, x):
                return original(self, s, ctx, **kw)
            h = self.proj(x, [hi - lo if k == m else 0 for k in range(len(sizes))]) + self.bias
            a, b, r = h.split([n, n, n * n], dim=-1)
            pre[lo:hi] = a
            h_post[lo:hi] = (2 * torch.sigmoid(b)).to(s.dtype)
            logits[lo:hi] = r.view(-1, n, n)
        start += size
    del wide
    h_res, mixed = s.new_empty(rows, n, n), s.new_empty(rows, c)
    if not (
        sinkhorn(logits, self.SINKHORN_ITERS, self.EPS, h_res)
        and _launch(
            "mhc_mix4_kernel", (rows, -(-c // 256)), s.device, s, pre, mixed, C=c, BLOCK=256, num_warps=4
        )
    ):
        return original(self, s, ctx, **kw)
    return h_post, h_res, mixed


def hyper_post(original, s: Tensor, out: Tensor, h_post: Tensor, h_res: Tensor, **kw) -> Tensor:
    tensors = (s, out, h_post, h_res)
    if (
        s.ndim == 3
        and s.shape[1] == 4
        and s.numel()
        and _ready(s, "mhc_post4_kernel")
        and all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == s.device for t in tensors)
    ):
        rows, _, c = s.shape
        if _launch(
            "mhc_post4_kernel", (rows, -(-c // 256)), s.device, s, out, h_post, h_res, s, C=c, BLOCK=256, num_warps=4
        ):
            return s
    return original(s, out, h_post, h_res, **kw)


def _norm_rope(src: Tensor, stride: int, heads: int, norm, sizes, index: Tensor, rope: Tensor) -> Tensor | None:
    rows, dim = index.shape[0], rope.shape[1]
    dst = src.new_empty(rows, heads, dim)
    b0, b1 = int(sizes[0]), int(sizes[0]) + int(sizes[1])
    ok = _launch(
        "norm_rope_kernel",
        (rows, heads // 8),
        src.device,
        src,
        norm.weight,
        rope,
        index,
        dst,
        stride,
        b0,
        b1,
        H=heads,
        HALF=dim // 2,
        eps=float(norm.eps),
        MULTI=norm.num_modality > 1,
        HB=8,
        num_warps=4,
    )
    return dst if ok else None


def attention_forward(module, original, self, x: Tensor, rope: Tensor, ctx) -> Tensor:
    H, G, D = self.num_heads_q, self.num_heads_kv, self.head_dim
    if not (
        x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[0]
        and rope.dtype == torch.float32
        and rope.shape == (x.shape[0], D)
        and rope.is_contiguous()
        and H % 8 == 0
        and G % 8 == 0
        and D in (64, 128, 256)
        and module.parallel.world_size() == 1
        and all(_ready(x, k) for k in ("norm_rope_kernel", "gate_perm_kernel"))
    ):
        return original(self, x, rope, ctx)
    rows = x.shape[0]
    xn = self.pre_norm(x, ctx.sizes)
    from . import moe_runtime as v2

    gate = v2.grouped_split_linear(self.linear_g, xn, ctx.sizes, None)
    if gate is None:
        gate = self.linear_g(xn.float(), ctx.sizes)
    gate = torch.sigmoid(gate).float().contiguous()
    qkv = self.linear_qkv(xn, ctx.sizes)
    del xn
    stride = self.q_size + 2 * self.kv_size
    q = k = None
    if qkv.is_contiguous() and qkv.dtype == torch.bfloat16:
        q = _norm_rope(qkv, stride, H, self.q_norm, ctx.sizes, ctx.inv_perm, rope)
        k = (
            _norm_rope(qkv[:, self.q_size :], stride, G, self.k_norm, ctx.sizes, ctx.inv_perm, rope)
            if q is not None
            else None
        )
    if k is None:
        del qkv, q
        return original(self, x, rope, ctx)
    v = qkv[:, self.q_size + self.kv_size :].reshape(rows, G, D).index_select(0, ctx.inv_perm)
    del qkv
    att = module.attention_with_sinks(q, k, v, self.sinks, ctx.valid)
    del q, k, v
    att = att.contiguous()
    gated = torch.empty_like(att)
    if not _launch(
        "gate_perm_kernel", (rows, H // 8), att.device, att, gate, ctx.perm, gated, H=H, D=D, HB=8, num_warps=4
    ):
        gated = (att[ctx.perm].float() * gate[..., None]).bfloat16()
    del att
    return self.linear_proj(gated.flatten(1), ctx.sizes)


def route(original, self, x: Tensor):
    from . import moe_runtime as v2

    fused = v2.route_layer(original, self, x)
    if fused is not None:
        return fused
    if not flag("RLD_MAGI2_FUSED") or x.shape[0] <= ROUTE_ROWS:
        return original(self, x)
    parts = [original(self, part) for part in x.split(ROUTE_ROWS)]
    return torch.cat([p for p, _ in parts], dim=1), torch.cat([i for _, i in parts], dim=1)


def install_fused(module, lora_module=None) -> None:
    """Wrap transformer operators in-place while preserving exact fallback when RLD_MAGI2_FUSED=0."""
    if getattr(module, "_rld_fused", False):
        return
    norm, attn, rt = module.RMSNorm.forward, module.Attention.forward, module.MultiHeadMoE._route
    pre, post = module.HyperConnection.pre, module.HyperConnection.post
    module.RMSNorm.forward = lambda self, x, sizes: norm_forward(norm, self, x, sizes)
    module.Attention.forward = lambda self, x, rope, ctx: attention_forward(module, attn, self, x, rope, ctx)
    module.MultiHeadMoE._route = lambda self, x: route(rt, self, x)
    module.HyperConnection.pre = lambda self, s, ctx, **kw: hyper_pre(pre, self, s, ctx, **kw)
    module.HyperConnection.post = staticmethod(lambda s, out, hp, hr, **kw: hyper_post(post, s, out, hp, hr, **kw))
    if lora_module is not None:
        from . import moe_runtime as v2

        v2.install_lora(lora_module)
    module._rld_fused = True


@lru_cache(maxsize=8)
def _h16(device: str) -> Tensor:
    h4 = 1 - 2 * torch.eye(4, dtype=torch.float32).flip(1)
    return (torch.kron(h4, h4) / 4.0).to(device).contiguous()


def swiglu_rotate(pair: Tensor, size: int, swiglu, rotate) -> Tensor:
    d = pair.shape[-1] // 2
    if (
        size == 256
        and d % 256 == 0
        and pair.ndim == 2
        and pair.shape[0]
        and pair.dtype == torch.bfloat16
        and pair.is_contiguous()
        and _ready(pair, "swiglu7_rotate_kernel")
    ):
        out = pair.new_empty(pair.shape[0], d)
        if _launch(
            "swiglu7_rotate_kernel",
            (pair.shape[0] * (d // 256),),
            pair.device,
            pair,
            _h16(str(pair.device)),
            out,
            D=d,
            num_warps=4,
        ):
            return out
    return rotate(swiglu(pair), size).contiguous()


class HeadSum:
    """Gather-based expert output reduction per head, eliminating atomics and FP32 row buffers."""

    def __init__(self, tokens: int, width: int, top_k: int, order: Tensor, dtype: torch.dtype) -> None:
        self.shape, self.top_k, self.order = (tokens, width), top_k, order
        self.fused = dtype == torch.bfloat16 and order.numel() == tokens * top_k and _ready(order, "head_reduce_kernel")
        self.dtype, self.device, self.weights = dtype, order.device, None
        self.rows = torch.empty(tokens * top_k, width, dtype=dtype, device=order.device) if self.fused else None
        self.sum = None if self.fused else torch.zeros(tokens, width, dtype=torch.float32, device=order.device)

    def slot(self, start: int, count: int) -> Tensor:
        if self.fused:
            return self.rows[start : start + count]
        return torch.empty(count, self.shape[1], dtype=self.dtype, device=self.device)

    def add(self, start: int, values: Tensor, tokens: Tensor, weights: Tensor) -> None:
        if self.fused:
            slot = self.rows[start : start + values.shape[0]]
            if slot.data_ptr() != values.data_ptr():
                slot.copy_(values)
            return
        self._index_add(self.sum, values, tokens, weights)

    @staticmethod
    def _index_add(total: Tensor, values: Tensor, tokens: Tensor, weights: Tensor) -> None:
        for lo in range(0, values.shape[0], 1 << 19):
            part = slice(lo, lo + (1 << 19))
            total.index_add_(0, tokens[part], values[part].float() * weights[part, None])

    def finish(self, out: Tensor, head: int, weights: Tensor) -> None:
        if self.fused:
            s, d = self.shape
            inv = torch.empty(self.order.numel(), dtype=torch.int32, device=self.device)
            inv[self.order] = torch.arange(self.order.numel(), dtype=torch.int32, device=self.device)
            if out.is_contiguous() and out.dtype == torch.bfloat16 and _launch(
                "head_reduce_kernel",
                (s,),
                self.device,
                self.rows,
                weights,
                inv,
                out,
                head,
                LH=out.shape[1],
                TOPK=self.top_k,
                D=d,
                num_warps=4,
            ):
                return
            self.sum = torch.zeros(s, d, dtype=torch.float32, device=self.device)
            self._index_add(self.sum, self.rows, self.order // self.top_k, weights)
        out[:, head] = self.sum


# ---------------------------------------------------------------------------
# 2. Resident non-MoE VRAM cache
# ---------------------------------------------------------------------------

_KEPT: dict[tuple, dict] = {}
_MOE_BANKS = (".mlp.moe_mlp.W_gate_up.", ".mlp.moe_mlp.W_down.")


def _store(wrapper) -> dict:
    store = getattr(wrapper, "_rld_store", None)
    if store is None:
        store = {"non_moe": {}}
        if flag("RLD_MAGI2_PERSIST_CACHE", "0"):
            store = _KEPT.setdefault((wrapper._rld_model, str(wrapper.device)), store)
        wrapper._rld_store = store
    return store


def _non_moe_bytes(reader) -> int:
    total = 0
    for key in reader.keys():
        if key.startswith("block.layers.") and not any(b in key for b in _MOE_BANKS) and not key.endswith(".comfy_quant"):
            lo, hi = reader.tensor_info(key)["data_offsets"]
            total += hi - lo
    return total


def expert_budget(wrapper, budget: int, model_path) -> int:
    """Subtract resident dense layers from ``vram_cache_gb`` so peak VRAM never grows."""
    wrapper._rld_model = str(model_path)
    if not getattr(wrapper, "_rld_seen", False):
        wrapper._rld_seen = True
        wrapper._rld_resident = False
        if (wrapper.device.type != "cuda" and not ALLOW_CPU_KERNELS) or wrapper.batch_size != 1 or not wrapper._rld_plain:
            return budget
        wrapper._rld_need = _non_moe_bytes(wrapper.reader)
        wrapper._rld_resident = flag("RLD_MAGI2_NONMOE_VRAM") and budget >= 3 * wrapper._rld_need
        store = _store(wrapper)
        if not wrapper._rld_resident:
            store["non_moe"].clear()
    if wrapper._rld_resident:
        budget -= wrapper._rld_need
    return max(0, budget)


def has_non_moe(wrapper, layer: int) -> bool:
    return getattr(wrapper, "_rld_resident", False) and layer in _store(wrapper)["non_moe"]


def no_prefetch(wrapper, layer: int) -> bool:
    skip = getattr(wrapper, "_rld_skip", None)
    return has_non_moe(wrapper, layer) or (skip is not None and layer == wrapper._moe_first and skip.candidate())


def non_moe(wrapper, layer: int, load) -> dict[str, Tensor]:
    if not getattr(wrapper, "_rld_resident", False):
        return load(layer)
    kept = _store(wrapper)["non_moe"]
    if layer not in kept:
        kept[layer] = {k: v.to(wrapper.device, copy=True) for k, v in load(layer).items()}
    return kept[layer]


def free_card(wrapper) -> None:
    wrapper._rld_resident = False
    store = _store(wrapper)
    store["non_moe"].clear()
    skip = getattr(wrapper, "_rld_skip", None)
    if skip is not None:
        skip.clear()


def close(wrapper) -> None:
    skip = getattr(wrapper, "_rld_skip", None)
    if skip is not None:
        skip.clear()
    wrapper._rld_store = None


def release_all() -> None:
    _KEPT.clear()


# ---------------------------------------------------------------------------
# 3. On-GPU drift-gated residual skip (Safe Skip)
# ---------------------------------------------------------------------------


class ResidualSkip:
    """Reuses ``R = h_38 - h_2`` across a gated step without disabling HeadStream prefetch."""

    SAMPLE = 4096
    PART = 8192

    def __init__(self, wrapper, preset: tuple[int, int, int, float]) -> None:
        self.w, self.preset = wrapper, preset
        self.safe = wrapper.cache_mode == SAFE_SKIP_MODE
        warmup, tail, self.limit, self.thr = preset
        if wrapper.total_steps < 6:
            raise ValueError("at least 6 steps required")
        last = wrapper.total_steps - tail
        self.steps = set(range(warmup, last))
        self.force = False
        self.thr_a = self.thr * 1.15
        if self.safe:
            total = wrapper.total_steps
            first = 3
            default = str(first)
            text = os.environ.get("RLD_MAGI2_SKIP_STEPS", "auto").strip().lower()
            asked = {int(t) for t in (default if text == "auto" else text).replace(" ", "").split(",") if t}
            self.steps = {s for s in asked if first <= s < total - 1}
            self.limit = 1
            self.thr = float(os.environ.get("RLD_MAGI2_SKIP_THR_V", self.thr))
            self.thr_a = float(os.environ.get("RLD_MAGI2_SKIP_THR_A", SAFE_AUDIO_LIMIT))
            self.force = os.environ.get("RLD_MAGI2_SKIP_POLICY", "gate").strip().lower() == "force"
        elif wrapper.cache_threshold_override is not None:
            self.thr = float(wrapper.cache_threshold_override)
            self.thr_a = self.thr * 1.15
        self.log: list[dict] = []
        self.clear()

    def clear(self) -> None:
        self.ref = self.start = self.residual = None

    def candidate(self) -> bool:
        return (
            self.w._step_idx in self.steps
            and self.w._consec_skips < self.limit
            and self.ref is not None
            and self.residual is not None
            and not (self.safe and self.w._total_skips >= 1)
        )

    def _sample(self, x: Tensor, ctx) -> tuple[Tensor, Tensor]:
        sizes = list(getattr(ctx, "sizes", None) or [x.shape[0], 0])
        v, a = int(sizes[0]), int(sizes[1]) if len(sizes) > 1 else 0
        rows = torch.linspace(0, max(v - 1, 0), min(v, self.SAMPLE), device=x.device).round().long()
        return x.index_select(0, rows).clone(), x[v : v + a].clone()

    @staticmethod
    def _drift(cur: Tensor, prev: Tensor) -> float:
        if not cur.numel():
            return 0.0
        cur, prev = cur.float(), prev.float()
        return float((cur - prev).abs().mean() / prev.abs().mean().clamp(min=1e-6))

    def decide(self, x: Tensor, ctx) -> Tensor | None:
        w = self.w
        if not self.candidate():
            return None
        cur = self._sample(x, ctx)
        dv, da = self._drift(cur[0], self.ref[0]), self._drift(cur[1], self.ref[1])
        hit = self.force or (dv <= self.thr and da <= self.thr_a)
        self.log.append({"step": w._step_idx, "video": dv, "audio": da, "skipped": hit})
        if not hit:
            return None
        w._drain_prefetches()
        w._skip_moe_this_step = True
        w._consec_skips += 1
        w._total_skips += 1
        for lo in range(0, x.shape[0], self.PART):
            part = slice(lo, lo + self.PART)
            x[part] = (x[part].float() + self.residual[part].to(x.device).float()).to(x.dtype)
        if not any(s > w._step_idx for s in self.steps) or (self.safe and w._total_skips >= 1):
            self.clear()
        return x

    def _buffer(self, x: Tensor) -> Tensor:
        where = os.environ.get("RLD_MAGI2_SKIP_STORE", "auto").strip().lower()
        if x.is_cuda and where != "gpu":
            free = (
                torch.cuda.mem_get_info(x.device)[0]
                + torch.cuda.memory_reserved(x.device)
                - torch.cuda.memory_allocated(x.device)
            )
            need = x.numel() * 2 + int((3.5 + 0.21 * x.shape[0] / 1000) * GIB)
            if where == "cpu" or free < need:
                return torch.empty(tuple(x.shape), dtype=x.dtype, pin_memory=True)
        return torch.empty_like(x)

    def begin(self, x: Tensor, ctx) -> None:
        self.w._consec_skips = 0
        self.clear()
        if self.w._step_idx + 1 in self.steps and not (self.safe and self.w._total_skips >= 1):
            self.ref = self._sample(x, ctx)
            self.start = self._buffer(x)
            self.start.copy_(x)

    def end(self, res: Tensor) -> None:
        if self.start is None:
            return
        for lo in range(0, res.shape[0], self.PART):
            part = slice(lo, lo + self.PART)
            self.start[part] = (res[part].float() - self.start[part].to(res.device).float()).to(self.start.dtype)
        self.residual, self.start = self.start, None

def lazy_tidy(original):
    """Leave the allocator alone only when strictly more than 3 GiB is free."""
    def tidy(device, wanted_gb):
        if (os.getenv("W4_TIDY") == "1" and device.type == "cuda"
                and torch.cuda.mem_get_info(device)[0] > 3 * GIB):
            return None
        return original(device, wanted_gb)

    return tidy
