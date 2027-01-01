"""Six Euler evaluations with per-step routing and protected non-video KV blocks."""
from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from unittest.mock import patch

GRIDS = MappingProxyType({"train6": tuple(i / 6 for i in range(6, -1, -1))})
_LOCK = threading.Lock()


def validate_request(kwargs: Mapping, *, active: bool = True) -> None:
    """Reject incompatible requests before invoking the sampler or setting defaults."""
    steps = kwargs.get("steps", 6)
    if type(steps) is not int or steps < 6 or (active and steps != 6):
        raise ValueError("train6 requires exactly 6 Euler steps")
    if active and kwargs.get("grid", "train6") != "train6":
        raise ValueError("train6 is the only supported grid")
    sigmas = kwargs.get("sigmas")
    if sigmas is not None and (len(sigmas) < 7 or (active and len(sigmas) != 7)):
        raise ValueError("train6 requires 7 sigma points for 6 Euler steps")

    if active and sigmas is not None and any(not math.isclose(float(x), y, rel_tol=0, abs_tol=1e-7)
                                             for x, y in zip(sigmas, Schedule().sigmas())):
        raise ValueError("expected shifted train6 points")


@dataclass(frozen=True)
class Schedule:
    """A zero ratio selects the tau threshold. Positive ratios retain video KV blocks."""

    grid: str = "train6"
    experts: tuple[int, ...] = (6,) * 6
    ratios: tuple[float, ...] = (0.0,) * 6
    protect: bool = True
    tau: float = -2.0
    profile_name: str = "turbo"
    resolution: str = "540p"

    def __post_init__(self) -> None:
        if self.grid not in GRIDS:
            raise ValueError(f"unknown grid {self.grid!r}; expected one of {sorted(GRIDS)}")
        n_steps = len(GRIDS[self.grid]) - 1
        if len(self.experts) != len(self.ratios) or len(self.experts) != n_steps:
            raise ValueError("schedule requires one expert count and one ratio per Euler step")
        if any(self.ratios[i] != 0 for i in (0, 1, 5)) or self.protect is not True or self.tau != -2:
            raise ValueError("steps 1, 2 and 6 must be dense with protected non-video blocks")
        if not all(type(k) is int and 1 <= k <= 8 for k in self.experts):
            raise ValueError("expert top_k must be an integer in 1..8")
        if not all(0.0 <= x < 1.0 and math.isfinite(x) for x in self.ratios) or not math.isfinite(self.tau):
            raise ValueError("ratios must be 0 (adaptive tau) or strictly in (0, 1); tau must be finite")

    @classmethod
    def from_profile(cls, profile: str, resolution: str = "540p") -> "Schedule":
        try:
            if resolution == "720p" and profile in PROFILES_720:
                return PROFILES_720[profile]
            if resolution != "540p":
                raise ValueError(f"unsupported resolution {resolution!r} for {profile}")
            return SCHEDULE_PROFILES[profile]
        except KeyError:
            raise ValueError(f"unknown preset {profile!r}") from None

    def sigmas(self, shift: float = 7.0) -> list[float]:
        return [shift * t / (1.0 + (shift - 1.0) * t) for t in GRIDS[self.grid]]

    def env_overrides(self) -> dict[str, str]:
        """Serialize schedule into matching ``RLD_MAGI2_W3_*`` and ``RLD_MAGI2_SCHED_*`` env strings."""
        tau_tag = f"tau{self.tau:g}"
        sol_parts = [tau_tag if r == 0.0 else f"{r:.2f}" for r in self.ratios]
        r_parts = ["0" if r == 0.0 else f"{r:.2f}" for r in self.ratios]
        k_str = ",".join(str(k) for k in self.experts)
        return {
            "RLD_MAGI2_W3_TOPK": k_str,
            "RLD_MAGI2_W3_SOL": ",".join(sol_parts),
            "RLD_MAGI2_W3_SOL_LOCK": "nonvideo" if self.protect else "none",
            "RLD_MAGI2_SCHED_ON": "1",
            "RLD_MAGI2_SCHED_STEPS": "6",
            "RLD_MAGI2_SCHED_PROFILE": self.profile_name,
            "RLD_MAGI2_SCHED_RESOLUTION": self.resolution,
            "RLD_MAGI2_SCHED_GRID": self.grid,
            "RLD_MAGI2_SCHED_K": k_str,
            "RLD_MAGI2_SCHED_R": ",".join(r_parts),
            "RLD_MAGI2_SCHED_PROTECT": "1" if self.protect else "0",
            "RLD_MAGI2_SCHED_TAU": f"{self.tau:.1f}" if self.tau == int(self.tau) else f"{self.tau:g}",
        }

    def kwargs(self) -> dict:
        return dict(
            steps=len(self.experts),
            top_k=self.experts[0],
            sigmas=self.sigmas(),
            video_shift=7.0,
            audio_shift=3.0,
            sampler_name="euler",
            scheduler="magi2_shifted",
            cache_mode="Off (Exact)",
            batch_size=1,
            attention_backend="Sol Sparse",
            save_resume_checkpoint=False,
        )

    @classmethod
    def from_env(cls) -> "Schedule | None":
        """Read schedule from RLD_MAGI2_SCHED_* environment variables; None when disabled."""
        def _get(key: str, default: str) -> str:
            return os.getenv(f"RLD_MAGI2_SCHED_{key}", default)

        if _get("ON", "0") != "1":
            return None
        validate_request({"steps": int(_get("STEPS", "6"))})
        base = cls.from_profile(_get("PROFILE", "turbo"), _get("RESOLUTION", "540p"))
        expected = base.env_overrides()
        for key, value in expected.items():
            if os.getenv(key, value) != value:
                raise ValueError(f"{key} conflicts with the six-step preset {base.profile_name}")
        return base


SCHEDULE_PROFILES = MappingProxyType({
    "turbo": Schedule(),
    "native24_fast": Schedule(ratios=(0., 0., .40, .25, .30, 0.), profile_name="native24_fast"),
    "native24": Schedule(ratios=(0.0, 0.0, 0.0, 0.30, 0.35, 0.0), profile_name="native24"),
    "native24_pure": Schedule(profile_name="native24_pure"),
})


PROFILES_720 = MappingProxyType({
    "turbo": Schedule(resolution="720p"),
    "native24_fast": Schedule(ratios=(0., 0., .35, .22, .27, 0.),
                              profile_name="native24_fast", resolution="720p"),
})


def sink_block_interval(video_tokens: int, valid_tokens: int, protect: bool = True) -> list[int]:
    """Compute the [start_block, end_block) sink interval for 64-token Sol Sparse blocks.

    K/V includes one appended learned sink row at index ``valid_tokens``.
    When ``protect=True``, every block from ``video_tokens // 64`` through ``valid_tokens // 64``
    inclusive (including any mixed video/audio boundary block) is locked into ``sink_blocks``.
    """
    if not 0 < video_tokens <= valid_tokens:
        raise ValueError("invalid sequence lengths: require 0 < video_tokens <= valid_tokens")
    end = valid_tokens // 64 + 1
    return [video_tokens // 64 if protect else end - 1, end]


@contextmanager
def installed(mr, schedule: Schedule | None):
    """Scope dynamic per-step hooks to one sequential, batch_size=1 Euler request."""
    if schedule is None:
        yield []
        return
    if not _LOCK.acquire(False):
        raise RuntimeError("only one active dynamic schedule per process is supported")
    try:
        import comfy_kitchen as ck

        mr.mp.ensure_magi2_imports()
        pkg = mr.mp.__package__
        seq = importlib.import_module(pkg + ".native.sequence").Sequence
        moe = importlib.import_module(pkg + ".native.transformer").MultiHeadMoE
        wrapper = mr.wops.StreamingMagi2Wrapper
        init, forward, route, sol = wrapper.__init__, seq.forward, moe._route, ck.sol_attn
        handles: list = []
        rows: list[dict] = []

        def capture(w, *a, **kw):
            init(w, *a, **kw)
            handles.append(w)

        def evaluate(s, model, *a, **kw):
            i = len(rows)
            if i >= len(schedule.experts) or len(handles) != 1 or handles[0].model is not model:
                raise RuntimeError("unexpected wrapper or extra Euler evaluation")
            w = handles[0]
            if w.cache_mode != "Off (Exact)":
                raise RuntimeError("dynamic schedule requires cache_mode='Off (Exact)'")
            k = schedule.experts[i]
            sinks = sink_block_interval(s.V, s.valid, schedule.protect)
            rows.append(
                dict(
                    k=k,
                    tokens=s.valid,
                    video=s.V,
                    sinks=sinks,
                    ratio=schedule.ratios[i],
                    tau=schedule.tau,
                    routes=0,
                    heads=0,
                    turbo_routes=0,
                    turbo_experts=0,
                )
            )
            old = w.top_k_override
            modules = [
                layer.mlp.moe_mlp
                for layer in model.block.layers
                if hasattr(layer.mlp, "moe_mlp")
            ]
            previous = [m.top_k for m in modules]
            try:
                w.top_k_override = k
                for m in modules:
                    m.top_k = k
                return forward(s, model, *a, **kw)
            finally:
                w.top_k_override = old
                for m, value in zip(modules, previous):
                    m.top_k = value

        def routed(m, *a, **kw):
            probs, ids = route(m, *a, **kw)
            if ids.shape[-1] != rows[-1]["k"] or probs.shape != ids.shape:
                raise RuntimeError("router ignored requested dynamic top_k")
            rows[-1]["routes"] += 1
            return probs, ids

        def sparse(q, k, v, *args, **kw):
            row = rows[-1]
            n = row["tokens"]
            bias = kw.get("key_bias")
            if (
                args
                or q.shape[1] != n
                or k.shape[1] != n + 1
                or k.shape != v.shape
                or bias is None
                or tuple(bias.shape) != (q.shape[0], n + 1)
                or kw.get("sink_blocks") not in (row["sinks"], sink_block_interval(row["video"], n, False))
                or kw.get("key_order_from") is not None
                or kw.get("q_offset", 0)
            ):
                raise RuntimeError("unexpected Sol Sparse layout; cannot guarantee protected KV")
            row["heads"] += q.shape[0] * q.shape[2]
            kw.update(sink_blocks=row["sinks"], tau=row["tau"], topk_ratio=row["ratio"])
            return sol(q, k, v, **kw)

        def counted(fn, key: str):
            def call(*a, **kw):
                out = fn(*a, **kw)
                if out is not None:
                    rows[-1][key] += 1
                return out

            return call

        with ExitStack() as stack:
            moe_rt = sys.modules.get("rld_magi2_turbo.kernels.moe_runtime")
            for name, key in (("route_layer", "turbo_routes"), ("run_experts", "turbo_experts")):
                if moe_rt is not None and hasattr(moe_rt, name):
                    stack.enter_context(patch.object(moe_rt, name, counted(getattr(moe_rt, name), key)))
            for obj, key, fn in (
                (wrapper, "__init__", capture),
                (seq, "forward", evaluate),
                (moe, "_route", routed),
                (ck, "sol_attn", sparse),
            ):
                stack.enter_context(patch.object(obj, key, fn))
            yield rows
            if len(rows) != len(schedule.experts) or any(
                r["routes"] != 36 or r["heads"] != 40 * 64 for r in rows
            ):
                raise RuntimeError(f"incomplete Euler/Sol/MoE path: {rows}")
    finally:
        _LOCK.release()


def sample(mr, schedule: Schedule | None = None, **kwargs):
    """Run ``mr.mp.sample_latents`` with an optional dynamic schedule; passthrough when None."""
    active = schedule if schedule is not None else Schedule.from_env()
    validate_request(kwargs, active=active is not None)
    if active is None:
        return mr.mp.sample_latents(**kwargs)
    if kwargs.get("sampler") is not None or kwargs.get("batch_size", 1) != 1:
        raise ValueError("custom samplers and batch_size != 1 are unsupported")
    kwargs.update(active.kwargs())
    if active.profile_name == "native24_fast":
        if not getattr(mr.mp.sample_latents, "_rld_guard", False) or Schedule.from_env() != active:
            raise ValueError("enable the matching fast preset on the patched backend")
        return mr.mp.sample_latents(**kwargs)
    with installed(mr, active):
        return mr.mp.sample_latents(**kwargs)
