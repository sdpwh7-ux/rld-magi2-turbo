"""CPU interpreter for Triton kernels used by offline unit tests.

Executes real Triton kernel source line-by-line using PyTorch tensors to validate indexing,
masking, types, rounding, and E2M1 dot_scaled arithmetic without requiring a CUDA GPU.
"""
from __future__ import annotations

import itertools
import sys
import types

import torch
import torch._dynamo  # Must load before replacing sys.modules["triton"]

_pid = [0, 0, 0]


class Ptr:
    def __init__(self, tensor, offset=0):
        assert tensor.is_contiguous() or tensor.ndim == 2, "kernels expect contiguous tensors"
        self.flat = torch.empty(0, dtype=tensor.dtype).set_(tensor.untyped_storage())
        self.base = tensor.storage_offset()
        self.offset = offset

    def __add__(self, other):
        new = object.__new__(Ptr)
        new.flat, new.base, new.offset = self.flat, self.base, self.offset + other
        return new

    def __sub__(self, other):
        return self + (-other)

    def index(self):
        return torch.as_tensor(self.offset).long() + self.base


def _check(p, i, mask):
    live = i if mask is None else i[torch.broadcast_to(torch.as_tensor(mask), i.shape)]
    if live.numel() and (int(live.min()) < 0 or int(live.max()) >= p.flat.numel()):
        raise IndexError(f"kernel access {int(live.min())}..{int(live.max())} outside {p.flat.numel()} elements")


def load(p, mask=None, other=None, **_):
    i = p.index()
    _check(p, i, mask)
    if mask is None:
        return p.flat[i]
    mask = torch.broadcast_to(torch.as_tensor(mask), i.shape)
    got = p.flat[torch.where(mask, i, 0)]
    return torch.where(mask, got, torch.as_tensor(0 if other is None else other).to(got.dtype))


def store(p, value, mask=None, **_):
    i = p.index()
    _check(p, i, mask)
    value = torch.broadcast_to(torch.as_tensor(value), i.shape).to(p.flat.dtype)
    if mask is None:
        p.flat[i] = value
    else:
        mask = torch.broadcast_to(torch.as_tensor(mask), i.shape)
        p.flat[i[mask]] = value[mask]


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)

    def __getitem__(self, grid):
        grid = tuple(grid) + (1,) * (3 - len(grid))

        def run(*args, num_warps=None, num_stages=None, **kw):
            args = [Ptr(a) if isinstance(a, torch.Tensor) else a for a in args]
            kw = {k: Ptr(v) if isinstance(v, torch.Tensor) else v for k, v in kw.items()}
            for _pid[0], _pid[1], _pid[2] in itertools.product(*map(range, grid)):
                self.fn(*args, **kw)

        return run


def dot(a, b, acc=None, out_dtype=None, **_):
    if out_dtype == torch.int32:
        return a.int() @ b.int() + (0 if acc is None else acc)
    if out_dtype == torch.float16:
        assert a.dtype in (torch.float16, torch.float8_e4m3fn), "BF16 does not accumulate in FP16"
        x, y = a.float(), b.float()
        out = torch.zeros(x.shape[0], y.shape[1], dtype=torch.float16)
        for k in range(0, x.shape[1], 2):
            out = (out.float() + x[:, k : k + 2] @ y[k : k + 2]).half()
        assert out.isfinite().all(), "FP16 overflow"
        return out
    return a.float() @ b.float() + (0 if acc is None else acc)


E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def dot_scaled(a, sa, fa, b, sb, fb, acc=None):
    """Reference PTX E2M1 block-scaled matrix multiply."""
    assert fa == fb == "e2m1" and a.dtype == b.dtype == torch.uint8 and sa.dtype == sb.dtype == torch.float8_e4m3fn
    m, half = a.shape
    assert b.shape[0] == half and sa.shape == (m, half // 8) and sb.shape == (b.shape[1], half // 8)

    def wide(q, s):
        codes = torch.stack([q & 15, q >> 4], -1).flatten(1).long()
        return E2M1[codes].double() * s.double().repeat_interleave(16, 1)

    out = (wide(a, sa) @ wide(b.t(), sb).t()).float()
    return out if acc is None else acc + out


def split(x):
    assert x.shape[-1] == 2
    return x[..., 0], x[..., 1]


def install():
    if "triton" in sys.modules and getattr(sys.modules["triton"], "__version__", None) == "interpreter":
        return
    tl = types.ModuleType("triton.language")
    pick = lambda f: (lambda x, axis=None, keep_dims=False: f(x) if axis is None else f(x, axis, keep_dims))
    scalar = lambda f: (lambda a, b: f(torch.as_tensor(a), torch.as_tensor(b, dtype=getattr(a, "dtype", None))))
    tl.__dict__.update(
        constexpr=object,
        load=load,
        store=store,
        program_id=lambda axis: torch.tensor(_pid[axis], dtype=torch.int32),
        arange=lambda a, b: torch.arange(a, b, dtype=torch.int32),
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        static_range=range,
        range=range,
        sum=pick(torch.sum),
        max=pick(lambda x, *a: torch.amax(x, *a)),
        exp=torch.exp,
        abs=torch.abs,
        rsqrt=torch.rsqrt,
        sigmoid=torch.sigmoid,
        where=lambda c, a, b: torch.where(torch.as_tensor(c), torch.as_tensor(a), torch.as_tensor(b)),
        clamp=torch.clamp,
        minimum=scalar(torch.minimum),
        maximum=scalar(torch.maximum),
        reshape=lambda x, *s: x.reshape(*s),
        permute=lambda x, dims: x.permute(*dims),
        trans=lambda x: x.t(),
        dot=dot,
        dot_scaled=dot_scaled,
        split=split,
        join=lambda a, b: torch.stack([a, b], -1),
        argmax=lambda x, axis: torch.argmax(x, axis),
        float16=torch.float16,
        int8=torch.int8,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        float8e4nv=torch.float8_e4m3fn,
        int32=torch.int32,
        int64=torch.int64,
        uint8=torch.uint8,
    )
    rint = types.SimpleNamespace(rint=torch.round)
    tl.extra = types.SimpleNamespace(cuda=types.SimpleNamespace(libdevice=rint))
    triton = types.ModuleType("triton")
    triton.language, triton.jit, triton.cdiv, triton.__version__ = tl, Kernel, lambda a, b: -(-a // b), "interpreter"
    sys.modules["triton"], sys.modules["triton.language"] = triton, tl
