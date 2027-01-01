"""SM120-only INT8 expert path. No alternate router is implemented."""
from __future__ import annotations

from types import MappingProxyType

import torch
from torch import Tensor

from . import moe_runtime as v2, ops as v1, step_dispatch as v3
try:
    from . import w4_kernels as K4
except (ImportError, OSError, RuntimeError):
    K4 = None

# Rows, K stride, warps, stages, L2 group. Down uses rows, columns, warps, stages.
CONFIG = MappingProxyType({"up": (64, 64, 4, 3, 8), "down": (64, 128, 8, 2),
                           "unpack": (16, 4), "route": None})
KERNELS = ("unpack4_up_kernel", "unpack4_down_kernel", "moe_up4_kernel")


def usable(x, f):
    return (K4 is not None and x.shape[2] % 256 == 0 and f % 256 == 0
            and (v1.ALLOW_CPU_KERNELS or (x.is_cuda and torch.cuda.get_device_capability(x.device) == (12, 0)))
            and all(v1._ready(x, name) for name in KERNELS))


def launch(name: str, grid: tuple, device: torch.device, *args, module=K4, **kw) -> None:
    if not v1._launch(name, grid, device, *args, _module=module, **kw):
        raise v2.KernelFailed(name)


def run_experts(x: Tensor, plan, weights, heads: list[int], books: tuple, groups: tuple, f: int, epb: int, check=None) -> Tensor:
    """Same contract as step_dispatch.run_experts("int8r", ...)."""
    S, H, d = x.shape
    E, R, dev = plan.experts, plan.rows, x.device
    bm, kb, warps, stages, group = CONFIG["up"]
    dbm, dbn, dwarps, dstages = CONFIG["down"]
    urows, drows = CONFIG["unpack"]
    h16, blocks = v1._h16(str(dev)), f // 64
    empty = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=dev)
    none = empty(1)
    rot, row = empty(H, S, d, t=torch.int8), empty(H, S)
    launch("rotate_pack3_kernel", (S * H,), dev, x, h16, rot, none, row, H, S, module=v3.K, D=d, Q=6, num_warps=4)
    parts = [(lo, min(lo + epb, E)) for lo in range(0, E, epb)]
    windows = [(lo, min(lo + v2.HIDDEN_ROWS, R)) for lo in range(0, R, v2.HIDDEN_ROWS)]
    tiles = {(p, r, b): plan.tiles(*p, *r, b) for p in parts for r in windows for b in {bm, dbm}}
    peak = books[0].abs().max().view(1)
    count = min(epb, E)
    up, up_scale = empty(count, 2 * f, d, t=torch.int8), empty(count, 2 * f)
    down, down_scale = empty(count, d, f, t=torch.int8), empty(count, d, blocks)
    most = min(R, v2.HIDDEN_ROWS)
    hidden, hidden_scale = empty(most, f, t=torch.int8), empty(most, blocks)
    result, out = empty(R, d, t=torch.bfloat16), empty(S, H, d, t=torch.bfloat16)
    if len(heads) != H:
        out.zero_()
    raw = lambda q: q.view(torch.uint8).contiguous()
    for h, got in zip(heads, weights):
        if check is not None:
            check()
        for p in parts:
            uq, usr, usc, dq, dsr, dsc = (t[p[0]:p[1]] for t in got)
            n, off = p[1] - p[0], plan.offsets[h, p[0]:]
            launch("unpack4_up_kernel", (n * (2 * f // urows),), dev, raw(uq), usr.contiguous(), usc.contiguous(), books[0], peak, off,
                   up, up_scale, N=2 * f, K=d, GS=groups[0], ROWS=urows, MERGE=True, num_warps=4)
            launch("unpack4_down_kernel", (n * (d // drows),), dev, raw(dq), dsr.contiguous(), dsc.contiguous(), books[1], h16, off,
                   down, down_scale, N=d, K=f, GS=groups[1], ROWS=drows, num_warps=4)
            for r in windows:
                table = tiles[p, r, bm][h]
                launch("moe_up4_kernel", (-(-table.shape[0] // group) * group * blocks,), dev, rot[h], row[h], plan.tokens[h],
                       up, up_scale, table, hidden, hidden_scale, r[0], p[0], table.shape[0],
                       D=d, F=f, BM=bm, KB=kb, GROUP=group, num_warps=warps, num_stages=stages)
                table = tiles[p, r, dbm][h]
                launch("moe_down_kernel", (table.shape[0] * (d // dbn),), dev, hidden, hidden_scale, down, down_scale, table, result,
                       r[0], p[0], module=v2.K, F=f, D=d, Q=3, BM=dbm, BN=dbn, num_warps=dwarps, num_stages=dstages)
        launch("head_reduce_kernel", (S,), dev, result, plan.weights[h], plan.inverse[h], out, h,
               module=v1.K, LH=H, TOPK=plan.top_k, D=d, num_warps=4)
    return out
