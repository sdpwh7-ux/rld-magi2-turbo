"""T2V / B=1 / train6 only. Step numbers in this module are one-based."""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from unittest.mock import patch


@dataclass(frozen=True)
class Policy:
    mode: str = "B"
    alpha: float = .5
    tau_skip: float = .16
    tau_audio: float = .35

    def __post_init__(self):
        if self.mode not in ("off", "B") or not .3 <= self.alpha <= .7:
            raise ValueError("mode off/B and alpha in [0.3, 0.7] required")
        if not all(0 < t <= 1 for t in (self.tau_skip, self.tau_audio)):
            raise ValueError("invalid drift thresholds")

    def allows(self, video, audio):
        return self.mode == "B" and 0 <= video < self.tau_skip and 0 <= audio < self.tau_audio


def predict(v3, v4, alpha=.5):
    if not .3 <= alpha <= .7:
        raise ValueError("damped Taylor coefficient outside [0.3, 0.7]")
    return v4 + alpha * (v4 - v3)


def snapshot(hidden, video, audio):
    # All token positions, 1/64 of channels. Copy compactly, never retain the 5 GiB backing tensor.
    if video <= 0 or audio <= 0 or hidden.shape[0] < video + audio:
        raise ValueError("invalid T2V hidden states")
    return hidden[:video+audio].detach().flatten(1)[:, ::64].clone()


def delta_l1(prev, cur, video):
    """Max local L1 over contiguous video blocks, and separate audio L1. No text dilution."""
    import torch
    if prev is None or cur.shape != prev.shape or not 0 < video < len(cur):
        return math.inf, math.inf
    def block(a, b, group):
        # fp32 per token, pad only reductions to an integral number of blocks
        diff = (a.float() - b.float()).abs().sum(1)
        mag = a.float().abs().sum(1)
        def sums(x):
            return torch.nn.functional.pad(x, (0, -len(x) % group)).view(-1, group).sum(1)
        d, m = sums(diff), sums(mag)
        return torch.where(m > 1e-6, d/m.clamp_min(1e-6), torch.inf).max()
    dv = block(prev[:video], cur[:video], 64)
    da = block(prev[video:], cur[video:], len(prev)-video)
    return tuple(torch.stack([dv, da]).tolist())


class _Predicted(Exception):
    """Exit after layer 2 has fully returned and its weights have already been unloaded."""


class Stepper:
    """Owned by one sample. Retain only velocity copies from steps 3,4 and one probe."""
    def __init__(self, wrapper, policy):
        if wrapper.total_steps != 6:
            raise ValueError("Mode B requires train6")
        if wrapper.cache_mode != "Off (Exact)" or wrapper.batch_size != 1:
            raise ValueError("disable upstream residual caching and batching")
        self.w, self.policy = wrapper, policy
        self.history, self.ref = [], None

    def _finish_prediction(self, count, row):
        w = self.w
        if count != 2 or w._step_idx != 4 or (w._heads is not None and w._heads.active):
            raise RuntimeError("cannot skip inside an active HeadStream or outside step 5")
        w._drain_prefetches()
        pred = tuple(predict(x, y, self.policy.alpha) for x, y in zip(*self.history))
        w._step_idx += 1
        row.update(skipped=True, real_layers=count)
        if w.layer_progress_cb is not None:
            for j in range(count+1, len(w.model.block.layers)+1):
                w.layer_progress_cb(j, len(w.model.block.layers))
        return pred

    def run(self, step, seq, forward, row):
        import torch
        w, mode = self.w, self.policy.mode
        layers = w.model.block.layers
        if not 1 <= step <= 6 or step != w._step_idx + 1:
            raise RuntimeError("Euler and wrapper counters diverged")
        row.update(skipped=False, real_layers=len(layers), headstream_available=w._heads is not None)
        if mode == "B" and step == 4:
            original = layers[1].forward
            def save(*a, **kw):
                h = original(*a, **kw)
                self.ref = snapshot(h, seq.V, seq.A)
                return h
            with patch.object(layers[1], "forward", save):
                out = forward()
        elif step == 5 and mode != "off":
            if len(self.history) != 2:
                raise RuntimeError("missing real velocity history")
            try:
                if w._moe_first != 2 or (w._heads is not None and w._heads.active):
                    raise RuntimeError("unexpected MoE boundary or active prefetch")
                original, start = layers[1].forward, w._start_heads
                def probe(*a, **kw):
                    h = original(*a, **kw)
                    dv, da = delta_l1(self.ref, snapshot(h, seq.V, seq.A), seq.V)
                    row.update(delta_L1=dv if math.isfinite(dv) else None,
                               audio_L1=da if math.isfinite(da) else None)
                    if self.policy.allows(dv, da):
                        raise _Predicted()
                    start()  # before the first MoE, continue this very same forward
                    return h
                try:
                    with patch.object(w, "_start_heads", lambda: None), patch.object(layers[1], "forward", probe):
                        out = forward()
                except _Predicted:
                    out = self._finish_prediction(2, row)
                if "delta_L1" not in row:
                    raise RuntimeError("probe hook did not execute")
            finally:
                self.history.clear()
                self.ref = None
        else:
            out = forward()
        if w._step_idx != step or len(out) != 2:
            raise RuntimeError("expected exactly one joint video/audio Euler evaluation")
        if mode != "off" and step in (3, 4):
            self.history.append(tuple(t.detach().float().clone() for t in out))
        if row["skipped"] and not all(torch.isfinite(t).all() for t in out):
            raise FloatingPointError("non-finite predicted velocity")
        return out



@dataclass
class Request:
    wrapper: object = None
    stepper: Stepper | None = None
    step: int = 0


_current: ContextVar[Request | None] = ContextVar("rld_taylor", default=None)


@contextmanager
def prediction():
    """Scope probe history to one sampler invocation, including exception cleanup."""
    if _current.get() is not None:
        raise RuntimeError("nested predictions are unsupported")
    state = Request()
    token = _current.set(state)
    try:
        yield state
        if state.step != 6:
            raise RuntimeError("expected six evaluations from the patched T2V backend")
    finally:
        _current.reset(token)


def register_wrapper(wrapper):
    state = _current.get()
    if state is not None:
        if state.wrapper is not None:
            raise RuntimeError("only one model wrapper per prediction")
        state.wrapper = wrapper


def evaluate(seq, model, forward):
    state = _current.get()
    if state is None:
        return forward()
    if state.wrapper is None or state.wrapper.model is not model:
        raise RuntimeError("unexpected model during prediction")
    if state.stepper is None:
        state.stepper = Stepper(state.wrapper, Policy())
    state.step += 1
    return state.stepper.run(state.step, seq, forward, {})
