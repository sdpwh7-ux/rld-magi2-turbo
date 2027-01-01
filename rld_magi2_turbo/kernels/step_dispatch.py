"""Per-step quantization format, tiling (BM=32/64), top_k, and Sol Sparse dispatcher.

SM120 uses the measured W4 expert tiles with the original FP32 router.

Environment switches (six entries for TOPK and SOL, scalar formats repeat):
  RLD_MAGI2_W3=1               0 disables all per-step overrides
  RLD_MAGI2_W3_MOE=            v2 | int8 | int8r | nvfp4
  RLD_MAGI2_W3_DENSE=          base
  RLD_MAGI2_W3_TOPK=           experts per token and head, 1..8
  RLD_MAGI2_W3_SOL=            ratio in (0, 1] or tau<float> (e.g. tau-2,tau-2,tau-2,0.30,0.35,tau-2)
  RLD_MAGI2_W3_SOL_LOCK=none   none | last | images | nonvideo
  RLD_MAGI2_W3_UP_BM, _DOWN_BM tile row size (32 or 64); default UP_BM=32, DOWN_BM=64
"""
from __future__ import annotations

import os
import re
from contextvars import ContextVar

import torch
from torch import Tensor

from . import moe_runtime as v2
from . import ops as v1

try:
    from . import triton_moe_v3 as K
except (ImportError, OSError, RuntimeError):
    K = None

GIB = 1024**3
MOE_FORMATS = ("v2", "int8", "int8r", "nvfp4")
DENSE_FORMATS = ("base",)
# Empirically measured optimal SM120 tiling: BM=32 for moe_up, BM=64 for moe_down.
UP_BM = {"int8": 32, "int8r": 32, "nvfp4": 32}
DOWN_BM = 64

_step: ContextVar[int] = ContextVar("rld_magi2_step", default=0)
# (last_image_start, first_image_start, video_end)
_lock: ContextVar[tuple[int, int, int] | None] = ContextVar("rld_magi2_lock", default=None)


def active() -> bool:
    return v1.flag("RLD_MAGI2_W3")


def entry(name: str, default: str = "") -> str:
    if not active():
        return default
    items = [t.strip().lower() for t in os.environ.get(name, "").split(",") if t.strip()]
    if name in ("RLD_MAGI2_W3_TOPK", "RLD_MAGI2_W3_SOL") and items and len(items) != 6:
        raise ValueError(f"{name} requires 6 entries")
    return items[min(_step.get(), len(items) - 1)] if items else default


def choice(name: str, allowed: tuple[str, ...]) -> str:
    got = entry(name, allowed[0])
    if got not in allowed:
        raise ValueError(f"{name}: {got!r} is not one of {', '.join(allowed)}")
    return got


def enter(wrapper) -> None:
    _step.set(int(wrapper._step_idx))


def set_top_k(moe) -> None:
    usual = moe.__dict__.setdefault("_rld_top_k", int(moe.top_k))
    k = int(entry("RLD_MAGI2_W3_TOPK") or usual)
    if not 1 <= k <= 8:
        raise ValueError(f"RLD_MAGI2_W3_TOPK: {k} is outside 1..8")
    moe.top_k = k


def install_sequence_hooks(sequence_cls) -> None:
    """Track non-video and reference-image KV token ranges on Sequence instances."""
    if getattr(sequence_cls, "_rld_w3_installed", False):
        return
    init, forward = sequence_cls.__init__, sequence_cls.forward

    def __init__(self, cfg, **kw):
        init(self, cfg, **kw)
        refs = kw["refs"]
        rows = [i.shape[-3] * i.shape[-2] * i.shape[-1] for i in refs.images]
        first = self.V + self.A + kw["text"].shape[0] + sum(a.shape[0] for a in refs.audios)
        last_img = first + sum(rows[:-1]) if rows and not refs.videos else self.V
        first_img = first if rows and not refs.videos else self.V
        self._rld_ranges = (last_img, first_img, self.V)

    def run(self, *args, **kw):
        token = _lock.set(self._rld_ranges)
        try:
            from ..taylor import evaluate

            return evaluate(self, args[0] if args else kw.get("model"), lambda: forward(self, *args, **kw))
        finally:
            _lock.reset(token)

    sequence_cls.__init__ = __init__
    sequence_cls.forward = run
    sequence_cls._rld_w3_installed = True


def sol_options(tau: float, valid: int) -> dict:
    """Compute tau, optional topk_ratio, and protected sink_blocks for ``ck.sol_attn``."""
    out: dict = {"tau": tau, "sink_blocks": [valid // 64, valid // 64 + 1]}
    if not active():
        return out
    text = entry("RLD_MAGI2_W3_SOL")
    if text.startswith("tau"):
        out["tau"] = float(text[3:])
    elif text:
        ratio = float(text)
        if not 0 < ratio <= 1:
            raise ValueError(f"RLD_MAGI2_W3_SOL: {text} is not in (0, 1]")
        out["tau"] = float(os.environ.get("RLD_MAGI2_SCHED_TAU", tau))
        out["topk_ratio"] = ratio
    lock = os.environ.get("RLD_MAGI2_W3_SOL_LOCK", "none").strip().lower()
    if lock not in ("none", "last", "images", "nonvideo"):
        raise ValueError(f"RLD_MAGI2_W3_SOL_LOCK: {lock!r} is not none, last, images, or nonvideo")
    ranges = _lock.get()
    if lock == "nonvideo" and (ranges is None or not 0 < ranges[2] <= valid):
        raise RuntimeError("missing or invalid video boundary for protected KV blocks")
    if lock != "none" and ranges is not None:
        idx = {"last": 0, "images": 1, "nonvideo": 2}[lock]
        out["sink_blocks"][0] = min(ranges[idx], valid) // 64
    return out


def launch(name: str, grid: tuple, device: torch.device, *args, **kw) -> None:
    if not v1._launch(name, grid, device, *args, _module=K, **kw):
        raise v2.KernelFailed(name)


def _tile(name: str, default: int) -> int:
    got = int(os.environ.get(name, "") or default)
    if got not in (32, 64):
        raise ValueError(f"{name}: {got} is not 32 or 64")
    return got


class Banks:
    """Unpacked expert weight banks for int8, int8r, and nvfp4."""

    def __init__(self, fmt: str, count: int, d: int, f: int, device: torch.device) -> None:
        self.fmt, self.d, self.f, self.device = fmt, d, f, device
        new = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=device)
        none = new(1)
        if fmt == "nvfp4":
            self.up = [new(count, 2 * f, d // 2, t=torch.uint8), new(count, 2 * f, d // 16, t=v1.FP8), None]
            self.down = [new(count, d, f // 2, t=torch.uint8), new(count, d, f // 16, t=v1.FP8), None]
        else:
            self.up = [
                new(count, 2 * f, d, t=torch.int8),
                *([none, new(count, 2 * f)] if fmt == "int8r" else [new(count, 2 * f, d // 64), None]),
            ]
            self.down = [new(count, d, f, t=torch.int8), new(count, d, f // 64), None]

    def fill(self, got: tuple, books: tuple, peaks: tuple, groups: tuple, offsets: Tensor, h16: Tensor) -> None:
        for (q, sr, sc), book, peak, gs, bank, unrotate in (
            (got[:3], books[0], peaks[0], groups[0], self.up, False),
            (got[3:], books[1], peaks[1], groups[1], self.down, True),
        ):
            n, k = bank[0].shape[1], self.f if unrotate else self.d
            grid = (q.shape[0] * n, k // 256)
            head = (q.view(torch.uint8).contiguous(), sr.contiguous(), sc.contiguous(), book)
            if self.fmt == "int8" or (self.fmt == "int8r" and unrotate):
                v2.launch(
                    "unpack_qtip_kernel",
                    grid,
                    self.device,
                    *head,
                    h16,
                    offsets,
                    bank[0],
                    bank[1],
                    N=n,
                    K=k,
                    GS=gs,
                    Q=3,
                    UNROTATE=unrotate,
                    num_warps=4,
                )
                continue
            nv = self.fmt == "nvfp4"
            launch(
                "unpack3_kernel",
                grid,
                self.device,
                *head,
                peak,
                h16,
                offsets,
                bank[0],
                bank[1].view(v1.FP8) if nv else bank[1],
                bank[1] if nv else bank[2],
                N=n,
                K=k,
                GS=gs,
                Q=4 if nv else 6,
                UNROTATE=unrotate,
                GAIN=K.WEIGHT_GAIN,
                num_warps=4,
            )
            if nv:
                bank[2] = head[2]


def run_experts(
    fmt: str, x: Tensor, plan, weights, heads: list[int], books: tuple, groups: tuple, f: int, epb: int, check=None
) -> Tensor:
    if fmt == "int8r" and os.environ.get("W4_MOE") == "1":
        from . import w4_moe

        if w4_moe.usable(x, f):
            return w4_moe.run_experts(x, plan, weights, heads, books, groups, f, epb, check)
    S, H, d = x.shape
    E, R, dev = plan.experts, plan.rows, x.device
    nv, rowwise = fmt == "nvfp4", fmt != "int8"
    bm, dbm = _tile("RLD_MAGI2_W3_UP_BM", UP_BM[fmt]), _tile("RLD_MAGI2_W3_DOWN_BM", DOWN_BM)
    warps, bn = v2.TILES[bm][1], 128 if nv else v2.TILES[dbm][0]
    h16 = v1._h16(str(dev))
    empty = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=dev)
    none = empty(1)
    rot = empty(H, S, d // 2, t=torch.uint8) if nv else empty(H, S, d, t=torch.int8)
    block = empty(H, S, d // 16, t=v1.FP8) if nv else none if rowwise else empty(H, S, d // 64)
    row = empty(H, S) if rowwise else none
    if rowwise:
        launch("rotate_pack3_kernel", (S * H,), dev, x, h16, rot, block, row, H, S, D=d, Q=4 if nv else 6, num_warps=4)
    else:
        v2.launch("rotate_pack_kernel", (S * H, d // 256), dev, x, h16, rot, block, H, S, D=d, Q=3, num_warps=4)
    parts = [(lo, min(lo + epb, E)) for lo in range(0, E, epb)]
    windows = [(lo, min(lo + v2.HIDDEN_ROWS, R)) for lo in range(0, R, v2.HIDDEN_ROWS)]
    tiles = {(p, r, b): plan.tiles(*p, *r, b) for p in parts for r in windows for b in {bm, dbm}}
    peaks = tuple(b.abs().max().view(1) for b in books)
    banks = Banks(fmt, min(epb, E), d, f, dev)
    most = min(R, v2.HIDDEN_ROWS)
    hidden = empty(most, f // 2, t=torch.uint8) if nv else empty(most, f, t=torch.int8)
    hidden_scale = empty(most, f // 16, t=v1.FP8) if nv else empty(most, f // 64)
    result, out = empty(R, d, t=torch.bfloat16), empty(S, H, d, t=torch.bfloat16)
    if len(heads) != H:
        out.zero_()
    for h, got in zip(heads, weights):
        if check is not None:
            check()
        for p in parts:
            banks.fill(tuple(t[p[0] : p[1]] for t in got), books, peaks, groups, plan.offsets[h, p[0] :], h16)
            for r in windows:
                table = tiles[p, r, bm][h]
                grid, tail = (table.shape[0] * (f // 64),), (table, hidden, hidden_scale, r[0], p[0])
                if rowwise:
                    launch(
                        "moe_up3_kernel",
                        grid,
                        dev,
                        rot[h],
                        block[h] if nv else none,
                        row[h],
                        plan.tokens[h],
                        *banks.up,
                        *tail,
                        D=d,
                        F=f,
                        Q=4 if nv else 6,
                        BM=bm,
                        GAIN=K.WEIGHT_GAIN if nv else 1.0,
                        GAIN_Y=K.HIDDEN_GAIN,
                        num_warps=warps,
                        num_stages=3,
                    )
                else:
                    v2.launch(
                        "moe_up_kernel",
                        grid,
                        dev,
                        rot[h],
                        block[h],
                        plan.tokens[h],
                        *banks.up[:2],
                        *tail,
                        D=d,
                        F=f,
                        Q=3,
                        BM=bm,
                        num_warps=warps,
                        num_stages=3,
                    )
                table = tiles[p, r, dbm][h]
                grid = (table.shape[0] * (d // bn),)
                if nv:
                    launch(
                        "moe_down3_kernel",
                        grid,
                        dev,
                        hidden,
                        hidden_scale,
                        *banks.down,
                        table,
                        result,
                        r[0],
                        p[0],
                        F=f,
                        D=d,
                        BM=dbm,
                        BN=bn,
                        GAIN=K.WEIGHT_GAIN * K.HIDDEN_GAIN,
                        num_warps=8 if dbm == 64 else 4,
                        num_stages=3,
                    )
                else:
                    v2.launch(
                        "moe_down_kernel",
                        grid,
                        dev,
                        hidden,
                        hidden_scale,
                        banks.down[:2][0],
                        banks.down[:2][1],
                        table,
                        result,
                        r[0],
                        p[0],
                        F=f,
                        D=d,
                        Q=3,
                        BM=dbm,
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
            raise v2.KernelFailed("head_reduce_kernel")
    return out


def moe_format(x: Tensor) -> str:
    fmt = choice("RLD_MAGI2_W3_MOE", MOE_FORMATS)
    if fmt in ("int8r", "nvfp4"):
        names = (
            "rotate_pack3_kernel",
            "unpack3_kernel",
            "moe_up3_kernel",
            *(("moe_down3_kernel",) if fmt == "nvfp4" else ()),
        )
        native = v1.ALLOW_CPU_KERNELS or (x.is_cuda and torch.cuda.get_device_capability(x.device) == (12, 0))
        if K is None or not native or not all(v1._ready(x, n) for n in names):
            v1.tell_once(f"RLD_MAGI2_W3_MOE={fmt} unavailable on this device; falling back to int8")
            return "int8"
    return fmt


# ---------------------------------------------------------------------------

def describe(steps: int) -> list[str]:
    """Human-readable per-step summary for logging and verification."""
    if steps < 6:
        raise ValueError("at least 6 steps required")
    lines, token = [], _step.set(0)
    try:
        for i in range(steps):
            _step.set(i)
            sol = entry("RLD_MAGI2_W3_SOL", "node")
            assert sol == "node" or re.fullmatch(r"tau-?[\d.]+|[\d.]+", sol), sol
            lines.append(
                f"step {i + 1}: moe={choice('RLD_MAGI2_W3_MOE', MOE_FORMATS)} "
                f"dense={choice('RLD_MAGI2_W3_DENSE', DENSE_FORMATS)} "
                f"top_k={entry('RLD_MAGI2_W3_TOPK', 'node')} sol={sol}"
            )
    finally:
        _step.reset(token)
    return lines
