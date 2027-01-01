"""Optional exact-sink INT8 attention. Cache decisions per request and tensor layout."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import warnings

import torch
from torch import Tensor

_decisions = ContextVar("rld_attention_checks", default=None)


@contextmanager
def attention_checks():
    token = _decisions.set({})
    try:
        yield
    finally:
        _decisions.reset(token)


def exact_rows(q: Tensor, k: Tensor, v: Tensor, sink: Tensor, rows: Tensor) -> Tensor:
    """FP32 reference for a few query rows."""
    H, _, D = q.shape
    logits = q.index_select(1, rows).float() @ k.float().transpose(-1, -2) * D**-0.5
    logits[..., -1] = sink[:, None]
    return torch.softmax(logits, -1) @ v.float()


def sample_rows(S: int, device) -> Tensor:
    """48 rows over the whole sequence and the last 16: audio, text and references sit there and have the outliers."""
    return torch.cat([torch.linspace(0, S - 1, 48, device=device).long(), torch.arange(max(0, S - 16), S, device=device)])


def error(y: Tensor, q, k, v, sink) -> float:
    rows = sample_rows(q.shape[1], q.device)
    want = exact_rows(q, k, v, sink, rows)
    got = y.index_select(1, rows).float()
    err = float((got - want).norm() / want.norm().clamp(min=1e-20))
    return err if err == err else float("inf")


def attend(ck, q, k, v, *args, **kw):
    """Keep Sol for sparse steps, unsupported layouts and failed calibration."""
    checks = _decisions.get()
    bias = kw.get("key_bias")
    if (checks is None or args or bias is None or q.ndim != 4 or q.shape[2] != 1
            or k.shape != v.shape or k.shape != (q.shape[0], q.shape[1]+1, 1, q.shape[3])
            or bias.shape != k.shape[:2] or q.dtype != torch.bfloat16
            or kw.get("topk_ratio") or kw.get("tau") != -2.0
            or set(kw) - {"tau", "key_bias", "topk_ratio", "sink_blocks"}):
        return ck.sol_attn(q, k, v, *args, **kw)
    key = (q.device, q.dtype, tuple(q.shape), tuple(k.shape), k.stride(), v.stride())
    if checks.get(key, True):
        try:
            # Only share KV when all heads actually alias the same storage.
            heads = slice(0, 1) if k.stride(0) == v.stride(0) == 0 else slice(None)
            part = q[:, :, 0], k[heads, :, 0], v[heads, :, 0], bias[:, -1].float()
            queries, keys, values, sink = part
            mask = sink.new_zeros(1, sink.numel(), 1, keys.shape[1])
            mask[..., -1] = sink[None, :, None]
            y = ck.int8_attention(queries[None], keys[None], values[None], attn_mask=mask)[0]
            if y.shape != queries.shape:
                raise ValueError("unexpected attention output shape")
            if key not in checks:
                err = error(y, *part)
                if not 0 <= err < 0.015:
                    raise ArithmeticError(f"relative L2 {err:.2%}")
                checks[key] = True
            return y[:, :, None]
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ArithmeticError, AttributeError, TypeError, ValueError, NotImplementedError) as exc:
            checks[key] = False
            warnings.warn(f"W4_ATTN falling back to Sol for {q.shape}: {exc}", RuntimeWarning)
    return ck.sol_attn(q, k, v, **kw)
