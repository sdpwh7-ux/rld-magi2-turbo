"""Offline tests for dynamic top_k schedule, full non-video KV sink_blocks, and CFR Clock."""
from __future__ import annotations

import math
from types import SimpleNamespace as NS

import pytest
import torch

from rld_magi2_turbo.clock import Clock
from rld_magi2_turbo.kernels import step_dispatch as v3
from rld_magi2_turbo.schedule import GRIDS, SCHEDULE_PROFILES, Schedule, sample, sink_block_interval


def test_sink_blocks_exact_boundary_coverage():
    assert sink_block_interval(37632, 46611, True) == [588, 729]
    assert sink_block_interval(30464, 39448, True) == [476, 617]
    assert sink_block_interval(30464, 39448, False) == [616, 617]
    for valid in (127, 128, 129, 192, 193, 640, 39448):
        for video in (1, 63, 64, 65, valid):
            start, stop = sink_block_interval(video, valid, protect=True)
            # Every non-video token index i in [video, valid] (including learned sink at index valid)
            # must fall inside [start, stop) in 64-token blocks.
            assert all(start <= i // 64 < stop for i in range(video, valid + 1))
            assert stop - 1 == valid // 64
    with pytest.raises(ValueError):
        sink_block_interval(100, 99)
    with pytest.raises(ValueError):
        sink_block_interval(0, 100)


def test_schedule_grids_sigmas_and_validation():
    for name, times in GRIDS.items():
        n = len(times) - 1
        s = Schedule(name, (6,) * n, (0.0,) * n)
        sigmas = s.sigmas()
        assert all(x > y for x, y in zip(sigmas, sigmas[1:]))
        kw = s.kwargs()
        assert kw["steps"] == n and kw["cache_mode"] == "Off (Exact)" and kw["attention_backend"] == "Sol Sparse"
    assert set(GRIDS) == {"train6"}
    assert Schedule().sigmas() == pytest.approx([1, 35/36, 14/15, 7/8, 7/9, 7/12, 0])

    for bad in (
        dict(grid="unknown"),
        dict(ratios=(0.0,) * 4),
        dict(experts=(9,) * 6),
        dict(experts=(0,) * 6),
        dict(ratios=(1.0,) * 6),
        dict(ratios=(math.nan,) * 6),
        dict(tau=math.inf),
    ):
        with pytest.raises(ValueError):
            Schedule(**bad)


def test_schedule_disabled_passthrough(clean_env):
    clean_env.setenv("RLD_MAGI2_SCHED_ON", "0")
    clean_env.setenv("RLD_MAGI2_SCHED_GRID", "invalid_ignored_when_off")
    x = torch.randn(8)
    opts = dict(sigmas=x, seed=42)

    def sampler(**kw):
        assert kw["sigmas"] is x and set(kw) == set(opts)
        return x

    out = sample(NS(mp=NS(sample_latents=sampler)), **opts)
    assert out is x


@pytest.mark.parametrize("n", range(6))
def test_short_schedule_rejected(n, clean_env):
    with pytest.raises(ValueError):
        Schedule(experts=(6,) * n, ratios=(0,) * n)
    with pytest.raises(ValueError):
        sample(None, Schedule(), steps=n)
    with pytest.raises(ValueError):
        sample(None, sigmas=[0] * (n + 1))
    clean_env.setenv("RLD_MAGI2_SCHED_ON", "1")
    clean_env.setenv("RLD_MAGI2_SCHED_STEPS", str(n))
    with pytest.raises(ValueError):
        Schedule.from_env()
    with pytest.raises(ValueError):
        v3.describe(n)
    clean_env.delenv("RLD_MAGI2_SCHED_STEPS")
    clean_env.setenv("RLD_MAGI2_SCHED_R", ",".join(["0"] * n))
    with pytest.raises(ValueError):
        Schedule.from_env()


def test_schedule_from_env(clean_env):
    assert set(SCHEDULE_PROFILES) == {"turbo", "native24", "native24_pure", "native24_fast"}
    clean_env.setenv("RLD_MAGI2_SCHED_ON", "1")
    assert Schedule.from_env() == Schedule()
    clean_env.setenv("RLD_MAGI2_SCHED_PROFILE", "native24")
    assert Schedule.from_env() == Schedule.from_profile("native24")
    clean_env.setenv("RLD_MAGI2_SCHED_GRID", "unknown")
    with pytest.raises(ValueError):
        Schedule.from_env()
    with pytest.raises(ValueError):
        Schedule.from_profile("unknown")


@pytest.mark.parametrize("name", list(SCHEDULE_PROFILES))
def test_step_dispatch_sol_options(clean_env, name):
    clean_env.setenv("RLD_MAGI2_W3", "1")
    schedule = Schedule.from_profile(name)
    for k, val in schedule.env_overrides().items():
        clean_env.setenv(k, val)
    token = v3._lock.set((35_248, 31_168, 30_464))
    try:
        for i, ratio in enumerate(schedule.ratios):
            v3._step.set(i)
            expected = {"tau": -2.0, "sink_blocks": [476, 617]}
            if ratio:
                expected["topk_ratio"] = ratio
            assert v3.sol_options(-4.0, 39_448) == expected
    finally:
        v3._lock.reset(token)


def test_step_dispatch_sol_options_locks(clean_env):
    clean_env.setenv("RLD_MAGI2_W3", "1")
    clean_env.setenv("RLD_MAGI2_W3_SOL", "0.25,0.30,0.35,tau-2,tau-2,tau-2")
    valid = 39_448
    ranges = (35_248, 31_168, 30_464)  # (last_img, first_img, V)
    token = v3._lock.set(ranges)
    try:
        for lock, expected_start in (("none", 616), ("last", 35_248 // 64), ("images", 31_168 // 64), ("nonvideo", 30_464 // 64)):
            clean_env.setenv("RLD_MAGI2_W3_SOL_LOCK", lock)
            v3._step.set(0)
            opt0 = v3.sol_options(-4.0, valid)
            assert opt0 == {"tau": -4.0, "topk_ratio": 0.25, "sink_blocks": [expected_start, 617]}
            v3._step.set(4)
            opt4 = v3.sol_options(-4.0, valid)
            assert opt4 == {"tau": -2.0, "sink_blocks": [expected_start, 617]}
    finally:
        v3._lock.reset(token)


def test_clock_plan_samples_and_trim():
    c = Clock.plan(12.5, 5.0)
    assert (c.frames, c.native_frames, c.T) == (63, 65, 17)
    assert c.samples(48000) == 241_920
    assert c.samples(44100) == 222_264
    info_540 = c.info(512, 896)
    info_720 = c.info(720, 1280)
    info_1080 = c.info(1088, 1920)
    assert info_540["duration"] == pytest.approx(5.04)
    assert info_540["video_tokens"] == 17 * 32 * 56
    assert info_720["video_tokens"] == 17 * 45 * 80
    assert info_1080["video_tokens"] == 17 * 68 * 120

    frames = torch.rand(65, 32, 64, 3)
    audio = {"waveform": torch.zeros(1, 2, 230_000), "sample_rate": 44100}
    f_trim, a_trim = c.trim(frames, audio, 12.5)
    assert len(f_trim) == 63 and a_trim["waveform"].shape[-1] == 222_264

    with pytest.raises(ValueError):
        Clock.plan(-1.0, 5.0)
    with pytest.raises(ValueError):
        Clock.plan(12.5, 35.0).guide_samples
    with pytest.raises(ValueError):
        c.info(510, 896)
