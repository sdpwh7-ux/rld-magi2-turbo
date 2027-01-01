"""Exercise release dispatch and the six-update sampler on CPU."""
import json
import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from rld_magi2_turbo import Schedule, enable, load_preset, taylor
from rld_magi2_turbo.apply import PRESET_DIR, guard_sampler, main
from rld_magi2_turbo.kernels import ops, step_dispatch, w4_attention, w4_kernels, w4_moe
from test_apply_and_presets import _synthetic_comfyui_repo


def test_router_is_not_replaceable(tmp_path):
    assert w4_moe.CONFIG["route"] is None
    with pytest.raises(TypeError):
        w4_moe.CONFIG["route"] = (16, 8)
    assert not hasattr(w4_kernels, "route" + "4_kernel")
    assert not hasattr(w4_moe, "route")
    assert not hasattr(ops, "fp8_forward") and not hasattr(step_dispatch, "dense_forward")
    assert w4_moe.CONFIG["up"] == (64, 64, 4, 3, 8)
    assert w4_moe.CONFIG["down"] == (64, 128, 8, 2)
    for name in ("turbo", "native24", "native24_pure", "native24_fast"):
        cfg = json.loads((PRESET_DIR / (name + ".json")).read_text())
        path = tmp_path / "bad.json"
        for edit in ({"route": [16, 8]}, {"prediction": "A"},
                     {"env": {**cfg["env"], "W4_ATTN": "1"}},
                     {"env": {**cfg["env"], "RLD_MAGI2_W3_DENSE": "nvfp4"}},
                     {"env": {**cfg["env"], "RLD_MAGI2_FP8": "1"}}):
            path.write_text(json.dumps({**cfg, **edit}))
            with pytest.raises(ValueError):
                load_preset(path)


@pytest.mark.parametrize("grid", ["tail" + "5", "train" + "4"])
def test_disallow_retired_grids(grid):
    with pytest.raises(ValueError):
        Schedule(grid=grid)
    with pytest.raises(ValueError):
        guard_sampler(lambda **kw: None)(grid=grid, steps=5)
    with pytest.raises(ValueError):
        Schedule.from_profile(grid)


@pytest.mark.parametrize("resolution,ratios", [
    ("540p", (0, 0, .40, .25, .30, 0)),
    ("720p", (0, 0, .35, .22, .27, 0)),
])
def test_fast_sol_and_sink(resolution, ratios):
    cfg = enable("native24_fast", resolution=resolution)
    assert Schedule.from_env() == cfg.schedule
    assert cfg.schedule.ratios == ratios
    for video, valid in [(111600, 111907), (55552, 55882), (65, 128)]:
        token = step_dispatch._lock.set((video+2, video+1, video))
        try:
            for i, keep in enumerate(ratios):
                step_dispatch.enter(NS(_step_idx=i))
                sol = step_dispatch.sol_options(-4, valid)
                assert sol["sink_blocks"] == [video//64, valid//64+1]
                assert sol["tau"] == -2 and sol.get("topk_ratio", 0) == keep
        finally:
            step_dispatch._lock.reset(token)
    for i in (0, 1, 5):
        unsafe = list(ratios)
        unsafe[i] = .5
        with pytest.raises(ValueError):
            Schedule(ratios=tuple(unsafe))


def fake_model(burst):
    layers = [NS(forward=lambda h: h) for _ in range(40)]
    model = NS(block=NS(layers=layers))
    events = []
    w = NS(total_steps=6, model=model, batch_size=1, _moe_first=2, _step_idx=0,
           _heads=NS(active=False), cache_mode="Off (Exact)", layer_progress_cb=None,
           _drain_prefetches=lambda: events.append(("drain", w._step_idx)),
           _start_heads=lambda: events.append(("start", w._step_idx)))

    class Seq:
        def __init__(self, cfg, **kw):
            self.V, self.A = 128, 2

        def forward(self, model):
            i = w._step_idx
            w._start_heads()
            h = torch.ones(131, 64)
            if i == 4 and burst is not None:
                h[burst] = 2
            for j, layer in enumerate(model.block.layers):
                events.append((i, j))
                h = layer.forward(h)
            w._step_idx += 1
            return torch.tensor([i + 1.]), torch.tensor([2.*(i + 1)])

    step_dispatch.install_sequence_hooks(Seq)
    seq = Seq(None, refs=NS(images=[], videos=[], audios=[]), text=torch.zeros(1))
    taylor.register_wrapper(w)
    outputs = [seq.forward(model) for _ in range(6)]
    return outputs, events


@pytest.mark.parametrize("burst,hit", [(None, True), (slice(64,128), False), (slice(128,130), False)])
def test_guarded_fast_request(burst, hit):
    cfg = enable("native24_fast")
    @guard_sampler
    def sample(**kw):
        assert kw["steps"] == 6 and kw["fps"] == 24
        return fake_model(burst)
    outputs, events = sample(**cfg.sample_kwargs())
    assert [int(j) for i,j in events if i == 4] == list(range(2 if hit else 40))
    assert [j for i,j in events if i == 5] == list(range(40))
    assert events.count(("start", 4)) == int(not hit)
    assert events.count(("drain", 4)) == int(hit)
    assert [x.item() for x in outputs[4]] == ([4.5, 9] if hit else [5, 10])
    assert [x.item() for x in outputs[5]] == [6, 12]
    assert taylor._current.get() is None


def test_mode_b_boundaries():
    policy = taylor.Policy()
    assert policy.allows(.1599, .3499)
    for v, a in [(.16, 0), (0, .35), (float("nan"), 0), (0, float("inf")), (-1, 0)]:
        assert not policy.allows(v, a)
    with pytest.raises(ValueError):
        taylor.Policy("A")
    cfg = enable("native24_fast")
    sample = guard_sampler(lambda **kw: None)
    with pytest.raises(ValueError):
        sample(**cfg.sample_kwargs(), first_frame=object())
    with pytest.raises(ValueError):
        sample(width=1280, height=720)
    with pytest.raises(RuntimeError, match="six evaluations"):
        sample(**cfg.sample_kwargs())
    assert taylor._current.get() is None


@pytest.mark.parametrize("free,skip", [(3*1024**3, False), (3*1024**3+1, True), (0, False)])
def test_tidy_threshold(free, skip, monkeypatch):
    calls = []
    tidy = ops.lazy_tidy(lambda dev, gb: calls.append(gb))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 96*1024**3))
    tidy(torch.device("cuda"), 1)
    enable("native24")
    tidy(torch.device("cpu"), 2)
    tidy(torch.device("cuda"), 3)
    assert calls == ([1, 2] if skip else [1, 2, 3])


def test_attention_shape_isolation(monkeypatch):
    calls = []
    def candidate(q, k, v, attn_mask):
        calls.append(q.shape[2])
        return torch.zeros_like(q)
    ck = NS(sol_attn=lambda *a, **kw: "sol", int8_attention=candidate)
    def run(n, ratio=0):
        q = torch.zeros(1, n, 1, 8, dtype=torch.bfloat16)
        k = torch.zeros(1, n+1, 1, 8, dtype=q.dtype)
        return w4_attention.attend(ck, q, k, k, key_bias=torch.zeros(1, n+1),
                                    tau=-2, topk_ratio=ratio, sink_blocks=[0,1])
    assert run(32) == "sol" and not calls
    monkeypatch.setattr(w4_attention, "error", lambda y, *args: .0168 if y.shape[1] == 32 else .002)
    with w4_attention.attention_checks():
        assert run(32, .25) == "sol" and not calls
        with pytest.warns(RuntimeWarning):
            assert run(32) == "sol"
        assert run(32) == "sol"
        assert isinstance(run(64), torch.Tensor)
        assert calls == [32, 64]
    with w4_attention.attention_checks():
        monkeypatch.setattr(w4_attention, "error", lambda *args: 0.)
        assert isinstance(run(32), torch.Tensor)
        def oom(*args, **kw):
            raise torch.cuda.OutOfMemoryError()
        ck.int8_attention = oom
        with pytest.raises(torch.cuda.OutOfMemoryError):
            run(64)


def test_fast_cli_and_switch(tmp_path, monkeypatch):
    _synthetic_comfyui_repo(tmp_path)
    monkeypatch.setattr(sys, "argv", ["rld-magi2-patch", "--repo", str(tmp_path),
                                      "--preset", "native24_fast", "--resolution", "720p", "--w4-attn"])
    main()
    ns = {}
    exec((tmp_path / "backend/pipeline.py").read_text(), ns)
    assert ns["_rld_config"] == load_preset("native24_fast", resolution="720p", attention=True)
    assert os.environ["W4_ATTN"] == "1"
    hooks = (tmp_path / "backend/w4a8_ops.py").read_text()
    assert "_rld_register(self)" in hooks and "lazy_tidy(tidy)" in hooks
    assert "_rld_attention.attend" in (tmp_path / "backend/attention.py").read_text()
    enable("native24_pure")
    assert os.environ["W4_ATTN"] == "0"
    with pytest.raises(ValueError):
        enable("native24_pure", attention=True)


@pytest.mark.parametrize("ranges", [None, (70, 70, 0), (70, 70, 70)])
def test_refuse_unknown_kv_boundary(ranges):
    enable("native24_fast")
    token = step_dispatch._lock.set(ranges)
    try:
        with pytest.raises(RuntimeError, match="boundary"):
            step_dispatch.sol_options(-2, 64)
    finally:
        step_dispatch._lock.reset(token)


def test_cli_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rld-magi2-patch", "--version"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == "rld-magi2-patch 0.3.0"
