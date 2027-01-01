"""Zero-synchronization GPU MoE routing, static-shape tile planning, and expert execution.

Eliminates the 576 per-step CPU-GPU syncs (.tolist(), bincount, Python tile lists) by sorting all
heads of a layer in one stable GPU sort and building fixed upper-bound tile tables on device.
"""
from __future__ import annotations

import os

import torch
from torch import Tensor

from . import ops as v1

try:
    from . import triton_moe_v2 as K
except (ImportError, OSError, RuntimeError):
    K = None

FORMATS: dict[str, tuple[int, torch.dtype]] = {
    "bf16": (0, torch.bfloat16),
    "fp16": (1, torch.float16),
    "fp8": (2, torch.float8_e4m3fn),
    "int8": (3, torch.int8),
}
TILES: dict[int, tuple[int, int]] = {64: (128, 8), 32: (64, 4)}
HIDDEN_ROWS = 1 << 19


class KernelFailed(RuntimeError):
    pass


def on(name: str) -> bool:
    return v1.flag("RLD_MAGI2_V2") and v1.flag(name)


def ready(t: Tensor, name: str) -> bool:
    return K is not None and v1._ready(t, name)


def launch(name: str, grid: tuple, device: torch.device, *args, **kw) -> None:
    if not v1._launch(name, grid, device, *args, _module=K, **kw):
        raise KernelFailed(name)


def gemm_format() -> tuple[int, torch.dtype]:
    name = os.environ.get("RLD_MAGI2_MOE_GEMM_DTYPE", "int8").strip().lower()
    if name not in FORMATS:
        v1.tell_once(f"RLD_MAGI2_MOE_GEMM_DTYPE={name} unknown; defaulting to int8")
        name = "int8"
    return FORMATS[name]


class Plan:
    """Device-only routing plan across all heads of an MoE layer (zero host reads)."""

    def __init__(self, ids: Tensor, probs: Tensor, experts: int) -> None:
        self.heads, tokens, self.top_k = ids.shape
        self.rows, self.experts = tokens * self.top_k, experts
        dev, H, R, E = ids.device, self.heads, self.rows, experts
        dtype = torch.int16 if H * E < 32767 else torch.int32
        first = torch.arange(H, device=dev)
        keys = (ids.reshape(H, R) + first[:, None] * E).to(dtype).flatten()
        keys, order = torch.sort(keys, stable=True)
        bounds = (first[:, None] * E + torch.arange(E + 1, device=dev)).to(dtype)
        self.offsets = torch.searchsorted(keys, bounds.flatten()).view(H, E + 1) - first[:, None] * R
        del keys
        self.weights = probs.reshape(-1).index_select(0, order).view(H, R).contiguous()
        shift = first[:, None] * R
        inverse = torch.empty(H * R, dtype=torch.int32, device=dev)
        inverse.scatter_(0, order, torch.arange(R, dtype=torch.int32, device=dev).repeat(H))
        self.inverse = inverse.view(H, R)
        self.tokens = ((order.view(H, R) - shift) // self.top_k).int()

    def tiles(self, e0: int, e1: int, r0: int, r1: int, bm: int) -> Tensor:
        """Build [H, T_max, 3] tile descriptors (start_row, end_row, expert) with empty padding."""
        n = e1 - e0
        starts, ends = self.offsets[:, e0:e1].clamp(r0, r1), self.offsets[:, e0 + 1 : e1 + 1].clamp(r0, r1)
        count = (ends - starts + bm - 1) // bm
        last = count.cumsum(1)
        size = (r1 - r0) // bm + n
        t = torch.arange(size, device=last.device).repeat(self.heads, 1)
        e = torch.searchsorted(last, t, right=True)
        used, e = e < n, e.clamp(max=n - 1)
        start = starts.gather(1, e) + (t - (last - count).gather(1, e)) * bm
        end = ends.gather(1, e)
        return torch.stack([torch.where(used, start, 0), torch.where(used, end, 0), e + e0], dim=2).int()


def route(x: Tensor, gate: Tensor, bias: Tensor, top_k: int, scale: float, part: int) -> tuple[Tensor, Tensor]:
    S, H, _ = x.shape
    E = gate.shape[1]
    probs = torch.empty(H, S, top_k, dtype=torch.float32, device=x.device)
    ids = torch.empty(H, S, top_k, dtype=torch.int64, device=x.device)
    for lo in range(0, S, part):
        rows = x[lo : lo + part]
        logits = torch.einsum("shd,hed->hse", rows.float(), gate).contiguous()
        launch(
            "route_topk_kernel",
            (H * rows.shape[0],),
            x.device,
            logits,
            bias,
            probs,
            ids,
            lo,
            rows.shape[0],
            S,
            float(scale),
            E=E,
            TOPK=top_k,
            KB=8,
            num_warps=4,
        )
        del logits
    return probs, ids


def route_layer(original, self, x: Tensor):
    H, E, k = self.local_heads, self.num_experts, int(self.top_k)
    if not (
        on("RLD_MAGI2_ROUTE_FUSED")
        and v1.flag("RLD_MAGI2_FUSED")
        and x.ndim == 3
        and x.shape[0]
        and 1 <= k <= 8 <= E
        and E & (E - 1) == 0
        and x.shape[1] == H
        and ready(x, "route_topk_kernel")
    ):
        return None
    rows = slice(self.head_start * E, (self.head_start + H) * E)
    try:
        return route(
            x,
            self.router.weight[rows].view(H, E, self.d_head).float(),
            self.router.expert_bias[rows].float().contiguous(),
            k,
            self.route_scale,
            v1.ROUTE_ROWS,
        )
    except KernelFailed:
        return None


def _weights(w, layer: int, heads: list[int], experts: int, pack, prefixes: tuple[str, str], stream):
    names = ("gu_q", "gu_sr", "gu_sc", "dn_q", "dn_sr", "dn_sc")
    if pack is not None and (pack["gu_q"].is_cuda or (w.device.type != "cuda" and w._io_pool is None)):
        w._prefetch_next_non_moe(layer + 1)
        for h in heads:
            yield tuple(pack[n][h * experts : (h + 1) * experts] for n in names)
        return
    if stream is not None:
        w._prefetch_next_non_moe(layer + 1)
        try:
            for h in heads:
                got = stream.get((layer, h))
                yield tuple(got[n] for n in names)
        finally:
            stream.done()
        return
    copy, pool = w._copy_stream, w._io_pool

    def fetch(i: int):
        slot = i % 2
        w._wait_slot(slot)
        return w._load_moe_batch_cpu(*prefixes, pack, heads[i] * experts, (heads[i] + 1) * experts, slot)

    card, ahead = w._to_gpu_async(fetch(0), slot=0), None
    try:
        for i in range(len(heads)):
            if i + 1 < len(heads) and pool is not None:
                ahead = pool.submit(fetch, i + 1)
            if copy is not None:
                torch.cuda.current_stream(w.device).wait_stream(copy)
                copy.wait_stream(torch.cuda.current_stream(w.device))
            yield card[:6]
            if i + 1 < len(heads):
                host, ahead = ahead.result() if ahead is not None else fetch(i + 1), None
                card = w._to_gpu_async(host, slot=(i + 1) % 2)
    finally:
        if ahead is not None:
            ahead.result()
        if copy is not None:
            copy.wait_stream(torch.cuda.current_stream(w.device))
        w._prefetch_next_non_moe(layer + 1)


class Banks:
    """Reusable unpacked weight staging buffers per expert batch."""

    def __init__(self, count: int, d: int, f: int, q: int, dtype: torch.dtype, device: torch.device) -> None:
        self.q, self.d, self.f, self.device = q, d, f, device
        self.up = torch.empty(count, 2 * f, d, dtype=dtype, device=device)
        self.down = torch.empty(count, d, f, dtype=dtype, device=device)
        scales = (lambda *s: torch.empty(*s, dtype=torch.float32, device=device)) if q else (lambda *s: torch.empty(1, device=device))
        self.up_scale, self.down_scale = scales(count, 2 * f, d // 64), scales(count, d, f // 64)

    def fill(self, got: tuple, books: tuple, groups: tuple, offsets: Tensor, h16: Tensor) -> None:
        for (q, sr, sc), book, gs, out, scale, unrotate in (
            (got[:3], books[0], groups[0], self.up, self.up_scale, False),
            (got[3:], books[1], groups[1], self.down, self.down_scale, True),
        ):
            n, k = out.shape[1:]
            launch(
                "unpack_qtip_kernel",
                (q.shape[0] * n, k // 256),
                self.device,
                q.view(torch.uint8).contiguous(),
                sr.contiguous(),
                sc.contiguous(),
                book,
                h16,
                offsets,
                out,
                scale,
                N=n,
                K=k,
                GS=gs,
                Q=self.q,
                UNROTATE=unrotate,
                num_warps=4,
            )


def run_experts(
    x: Tensor, plan: Plan, weights, heads: list[int], books: tuple, groups: tuple, f: int, epb: int, check=None
) -> Tensor:
    S, H, d = x.shape
    E, R, dev = plan.experts, plan.rows, x.device
    q, dtype = gemm_format()
    bm = 32 if os.environ.get("RLD_MAGI2_MOE_BM", "32").strip() == "32" else 64
    bn, up_warps = TILES[bm]
    h16 = v1._h16(str(dev))
    empty = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=dev)
    rot, rot_scale = empty(H, S, d, t=dtype), empty(H, S, d // 64) if q else empty(1)
    launch("rotate_pack_kernel", (S * H, d // 256), dev, x, h16, rot, rot_scale, H, S, D=d, Q=q, num_warps=4)
    parts = [(lo, min(lo + epb, E)) for lo in range(0, E, epb)]
    windows = [(lo, min(lo + HIDDEN_ROWS, R)) for lo in range(0, R, HIDDEN_ROWS)]
    tiles = {(p, r): plan.tiles(*p, *r, bm) for p in parts for r in windows}
    banks = Banks(min(epb, E), d, f, q, dtype, dev)
    most = min(R, HIDDEN_ROWS)
    hidden, hidden_scale = empty(most, f, t=dtype), empty(most, f // 64) if q else empty(1)
    result = empty(R, d, t=torch.bfloat16)
    out = empty(S, H, d, t=torch.bfloat16)
    if len(heads) != H:
        out.zero_()
    for h, got in zip(heads, weights):
        if check is not None:
            check()
        for p in parts:
            banks.fill(tuple(t[p[0] : p[1]] for t in got), books, groups, plan.offsets[h, p[0] :], h16)
            for r in windows:
                table = tiles[p, r][h]
                launch(
                    "moe_up_kernel",
                    (table.shape[0] * (f // 64),),
                    dev,
                    rot[h],
                    rot_scale[h] if q else rot_scale,
                    plan.tokens[h],
                    banks.up,
                    banks.up_scale,
                    table,
                    hidden,
                    hidden_scale,
                    r[0],
                    p[0],
                    D=d,
                    F=f,
                    Q=q,
                    BM=bm,
                    num_warps=up_warps,
                    num_stages=3,
                )
                launch(
                    "moe_down_kernel",
                    (table.shape[0] * (d // bn),),
                    dev,
                    hidden,
                    hidden_scale,
                    banks.down,
                    banks.down_scale,
                    table,
                    result,
                    r[0],
                    p[0],
                    F=f,
                    D=d,
                    Q=q,
                    BM=bm,
                    BN=bn,
                    num_warps=8,
                    num_stages=3,
                )
        if not v1._launch(
            "head_reduce_kernel",
            (S,),
            dev,
            result,
            plan.weights[h],
            plan.inverse[h],
            out,
            h,
            LH=H,
            TOPK=plan.top_k,
            D=d,
            num_warps=4,
        ):
            raise KernelFailed("head_reduce_kernel")
    return out


NEEDED = ("rotate_pack_kernel", "unpack_qtip_kernel", "moe_up_kernel", "moe_down_kernel", "head_reduce_kernel")


def experts(w, layer: int, moe, pack, prefixes: tuple[str, str], books: tuple, groups: tuple, rotations: tuple, plain_qtip: bool, base):
    """Drop-in replacement for batched 2-bit QTIP expert execution."""

    def run(x: Tensor, probs: Tensor, ids: Tensor) -> Tensor:
        stream = w._heads if w._heads is not None and w._heads.active and not (pack is not None and pack["gu_q"].is_cuda) else None
        if not (
            on("RLD_MAGI2_MOE_FUSED")
            and v1.flag("RLD_MAGI2_FUSED")
            and plain_qtip
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.ndim == 3
            and x.shape[0]
            and x.shape[2] % 256 == 0
            and moe.d_expert % 256 == 0
            and rotations == (256, 256)
            and all(b is not None for b in books)
            and (pack is not None or stream is not None)
            and all(ready(x, n) for n in NEEDED)
        ):
            return base(x, probs, ids)
        heads = [h for h in range(x.shape[1]) if moe.head_start + h < moe.num_heads]
        source = _weights(w, layer, heads, moe.num_experts, pack, prefixes, stream)
        try:
            from . import step_dispatch as v3

            fmt = v3.moe_format(x)
            plan = Plan(ids, probs, moe.num_experts)
            if fmt != "v2":
                return v3.run_experts(
                    fmt, x, plan, source, heads, tuple(b.contiguous() for b in books), groups, moe.d_expert, w.experts_per_batch, w.interrupt_cb
                )
            return run_experts(
                x, plan, source, heads, tuple(b.contiguous() for b in books), groups, moe.d_expert, w.experts_per_batch, w.interrupt_cb
            )
        except KernelFailed as exc:
            v1.tell_once(f"MoE fused path failed at {exc}; falling back to baseline")
            source.close()
            if stream is not None:
                stream.stop()
            return base(x, probs, ids)
        finally:
            source.close()

    return run


def split_linear(x: Tensor, weight: Tensor, bias: Tensor | None, eps: float, out: Tensor) -> bool:
    N, C = weight.shape
    if not (
        on("RLD_MAGI2_LINEAR_SPLIT")
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[0]
        and C % 64 == 0
        and weight.dtype == torch.float32
        and out.dtype == torch.float32
        and out.is_contiguous()
        and N <= 64
        and ready(x, "split_linear_kernel")
    ):
        return False
    nb = 32 if N <= 32 else 64
    two = torch.zeros(2, nb, C, dtype=torch.bfloat16, device=x.device)
    two[0, :N] = weight
    two[1, :N] = weight - two[0, :N].float()
    try:
        launch(
            "split_linear_kernel",
            (-(-x.shape[0] // 64),),
            x.device,
            x,
            two,
            out if bias is None else bias,
            out,
            x.shape[0],
            C=C,
            N=N,
            NB=nb,
            NORM=bias is not None,
            eps=float(eps),
            BM=64,
            num_warps=4 if nb == 32 else 8,
            num_stages=3,
        )
    except KernelFailed:
        return False
    return True


def grouped_split_linear(linear, x: Tensor, sizes, bias: Tensor | None, eps: float = 1e-6) -> Tensor | None:
    if "forward" in linear.__dict__ or linear.weight.device != x.device:
        return None
    m, n = linear.num_modality, linear.out_features
    out = torch.empty(x.shape[0], n, dtype=torch.float32, device=x.device)
    start = 0
    for i, rows in enumerate([x.shape[0]] if m == 1 else sizes):
        if rows and not split_linear(x[start : start + rows], linear.weight[i * n : (i + 1) * n], bias, eps, out[start : start + rows]):
            return None
        start += rows
    return out


def install_lora(lora) -> None:
    """In-place LoRA branch accumulation (addmm_) eliminating intermediate [rows, out] allocations."""
    if getattr(lora, "_rld_v2_lora", False):
        return
    original = lora.apply_lora_delta

    def apply_lora_delta(out, x, sizes, num_modality, adapters):
        if not (
            on("RLD_MAGI2_LORA_INPLACE")
            and num_modality == 1
            and x.shape[0]
            and out.ndim == 2
            and out.is_contiguous()
            and all(a.ndim == 2 and b.ndim == 2 and a.dtype == b.dtype == out.dtype for a, b, _ in adapters)
        ):
            return original(out, x, sizes, num_modality, adapters)
        for a, b, scale in adapters:
            out.addmm_(torch.nn.functional.linear(x.to(a.dtype), a), b.t(), alpha=scale)
        return out

    lora.apply_lora_delta = apply_lora_delta
    lora._rld_v2_lora = True
