"""Offline tests for drop-in enable()/disable(), JSON presets, and reversible ComfyUIPatcher."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import rld_magi2_turbo
from rld_magi2_turbo import Schedule
from rld_magi2_turbo.apply import ComfyUIPatcher, PRESET_DIR, disable, enable, guard_sampler, load_preset, main


@pytest.mark.parametrize("name,fps,output,ratios", [
    ("turbo", 12.5, 25, (0,) * 6),
    ("native24_fast", 24, 24, (0, 0, .40, .25, .30, 0)),
    ("native24", 24, 24, (0, 0, 0, .30, .35, 0)),
    ("native24_pure", 24, 24, (0,) * 6),
])
def test_preset(name, fps, output, ratios, monkeypatch):
    cfg = enable(name)
    assert cfg == load_preset(PRESET_DIR / (name + ".json"))
    assert cfg.name == cfg.schedule_profile == name
    assert cfg.version == "0.3.0" and cfg.route is None
    assert cfg.prediction == ("B" if name == "native24_fast" else "off")
    assert [cfg.env[k] for k in ("W4_MOE", "W4_TIDY", "W4_ATTN")] == ["1", "1", "0"]
    assert (cfg.width, cfg.height, cfg.tile_size) == (896, 512, 0)
    assert (cfg.vram_cache_gb, cfg.ram_cache_gb, cfg.experts_per_batch) == (64, 78, 128)
    assert cfg.clock.fps == cfg.native_fps == fps and cfg.output_fps == output
    assert cfg.clock.frames == (63 if cfg.rife else 120)
    assert cfg.schedule.grid == "train6" and cfg.schedule.experts == (6,) * 6
    assert cfg.schedule.ratios == ratios and cfg.schedule.tau == -2 and cfg.schedule.protect
    assert Schedule.from_env() == cfg.schedule
    for key, value in cfg.schedule.env_overrides().items():
        assert os.environ[key] == cfg.env[key] == value
    assert cfg.env["RLD_MAGI2_ROUTE_FUSED"] == "1"
    assert [cfg.env["RLD_MAGI2_W3_" + k] for k in ("MOE", "DENSE", "UP_BM", "DOWN_BM")] == [
        "int8r", "base", "32", "64"]
    kw = cfg.sample_kwargs()
    assert kw["fps"] == fps and kw["steps"] == 6 and len(kw["sigmas"]) == 7
    from rld_magi2_turbo import rife_gpu
    monkeypatch.setattr(rife_gpu, "RifeEngine", lambda **kw: kw)
    monkeypatch.setattr(rife_gpu, "render_mp4", lambda *a, engine: engine)
    assert cfg.render(None, None, None) == ({"batch": 8, "scale": 1} if name == "turbo" else None)
    disable()


def test_720p_and_switch():
    assert {p.stem for p in PRESET_DIR.glob("*.json")} == set(rld_magi2_turbo.SCHEDULE_PROFILES)
    enable("native24")
    cfg = enable(resolution="720p")
    assert cfg.name == "turbo" and Schedule.from_env() == Schedule(resolution="720p")
    assert (cfg.width, cfg.height, cfg.tile_size) == (1280, 720, 512)
    with pytest.raises(ValueError):
        load_preset("native24", resolution="720p")
    disable()


@pytest.mark.parametrize("n", range(6))
def test_reject_short_json_and_patched_sampler(tmp_path, n):
    raw = json.loads((PRESET_DIR / "turbo.json").read_text())
    path = tmp_path / "bad.json"
    for target, key, value in [
        ("schedule", "experts", [6] * n), ("schedule", "ratios", [0] * n),
        ("schedule", "steps", n), ("env", "RLD_MAGI2_W3_TOPK", ",".join(["6"] * n))
    ]:
        path.write_text(json.dumps({**raw, target: {**raw[target], key: value}}))
        with pytest.raises(ValueError):
            enable(path)
    enable()
    sampler = guard_sampler(lambda steps, **kw: (steps, kw))
    with pytest.raises(ValueError):
        sampler(n)
    with pytest.raises(ValueError):
        sampler(6, sigmas=[0] * (n + 1))
    assert sampler(6)[1]["fps"] == 12.5
    disable()


def test_enable_and_disable_roundtrip():
    assert enable() == load_preset("turbo")
    disable()
    assert os.environ["RLD_MAGI2_FUSED"] == "0"
    assert os.environ["RLD_MAGI2_V2"] == "0"
    assert os.environ["RLD_MAGI2_W3"] == "0"
    assert os.environ["RLD_MAGI2_SCHED_ON"] == "0"
    assert "RLD_MAGI2_W3_MOE" not in os.environ
    assert "RLD_MAGI2_SCHED_PROFILE" not in os.environ

    with pytest.raises(FileNotFoundError):
        load_preset("nonexistent_preset")


def _synthetic_comfyui_repo(root: Path) -> None:
    """Create minimal syntactically valid files containing every anchor expected by ComfyUIPatcher."""
    (root / "backend").mkdir(parents=True, exist_ok=True)
    ops_src = (
        "from .card_memory import tidy\n"
        "class StreamingMagi2Wrapper:\n"
        "    def __init__(self, batch_size, progressive_experts_dir, progressive_bpw, safetensors_path):\n"
        "        self.batch_size = max(1, int(batch_size))\n"
        "    def set_cache(self, gb):\n"
        "        self.vram_cache_bytes = int(max(0.0, gb) * 1024**3)\n"
        "    def oom(self):\n"
        '        """After an out of memory error: no expert weights stay on the card any more."""\n'
        "        pass\n"
        "    def close(self) -> None:\n"
        "        pass\n"
        "    def _get_non_moe_dict(self, layer_idx: int) -> dict[str, Tensor]:\n"
        "        return {}\n"
        "    def _prefetch(self, next_idx):\n"
        "        if (\n"
        "            False\n"
        "            or next_idx in self._layer_non_moe_cache\n"
        "        ):\n"
        "            return\n"
        "    def _load(self, layer_idx, moe, mod, prefix, q, sr, sc, cb_f, gs, rot, dequant_w4a8, _make_w4a8_linear):\n"
        "        layer = self.model.block.layers[layer_idx]\n"
        "        last_layer.set(layer_idx)\n"
        "        if True:\n"
        "            if True:\n"
        "                mod.forward = _make_w4a8_linear(mod, q, sr, sc, cb_f, gs, rot)\n"
        "        if True:\n"
        "            if True:\n"
        "                moe.top_k = max(1, min(int(self.top_k_override), moe.num_experts))\n"
        "        def _batched_experts(x, probs, ids):\n"
        "            if True:\n"
        "                def _head_routing(h):\n"
        "                    return tokens, weights, head_x, head_x_rot, counts\n"
        "                for h in range(1):\n"
        "                    if True:\n"
        "                        if head_out is not None:\n"
        "                            out[:, head_now] = head_out\n"
        "                        tokens, weights, head_x, head_x_rot, all_counts = _head_routing(h)\n"
        "                        head_now, head_out = h, torch.zeros(S, d, dtype=torch.float32, device=x.device)\n"
        "                        if True:\n"
        "                            sub_outputs = torch.empty(sub_tokens_n, d, dtype=x.dtype, device=dev)\n"
        "                            if True:\n"
        "                                if True:\n"
        "                                    hidden = _swiglu7_fast(gu_out)\n"
        "                                    del gu_out\n"
        "                                    hidden_rot = rotate_groups(hidden, dn_rot).contiguous()\n"
        "                                    del hidden\n"
        "                                    sub_outputs[rel_tok] = hidden_rot\n"
        "                    for lo in range(0, sub_tokens_n, 1 << 19):  # FP32 copies of a long video would take GBs\n"
        "                        part = slice(lo, lo + (1 << 19))\n"
        "                        head_out.index_add_(0, sub_toks[part], sub_outputs[part].float() * sub_wts[part, None])\n"
        "                if head_out is not None:\n"
        "                    out[:, head_now] = head_out\n"
        "                return out\n"
        "        if True:\n"
        "            moe._experts = _batched_experts\n"
    )
    pipe_src = (
        "def sample_latents(**kwargs): return kwargs\n"
        "def patch_mhc(magi2_mod):\n"
        "    if True:\n"
        "        magi2_mod._magi2_w4a8_mhc_patched = True\n"
    )
    attn_src = (
        "from contextvars import ContextVar\n"
        "import torch\n\n"
        "backend = ContextVar('backend')\n"
        "def run_sol(ck, q, k, v, tau, logits, valid):\n"
        "    return ck.sol_attn(\n"
        "                            q, k, v,\n"
        "                            tau=tau, key_bias=logits, sink_blocks=[valid // 64, valid // 64 + 1])\n"
    )
    (root / "backend/w4a8_ops.py").write_text(ops_src, encoding="utf-8")
    (root / "backend/pipeline.py").write_text(pipe_src, encoding="utf-8")
    (root / "backend/attention.py").write_text(attn_src, encoding="utf-8")


def test_comfyui_patcher_apply_idempotent_and_revert(tmp_path):
    repo = tmp_path / "MAGI-2-ComfyUI"
    _synthetic_comfyui_repo(repo)
    before = {f: (repo / f).read_bytes() for f in ("backend/w4a8_ops.py", "backend/pipeline.py", "backend/attention.py")}

    patcher = ComfyUIPatcher(repo)
    assert patcher.state() is None
    patcher.apply()
    assert patcher.state() is not None and not patcher.state().get("stale")
    patched = {f: (repo / f).read_bytes() for f in before}
    assert patched != before

    # Applying twice is idempotent
    patcher.apply()
    assert {f: (repo / f).read_bytes() for f in before} == patched

    # Reverting restores bit-identical original files
    assert patcher.revert() is True
    assert {f: (repo / f).read_bytes() for f in before} == before
    assert patcher.state() is None
    assert patcher.revert() is False

    # Detects local modifications unless --force is passed
    patcher.apply()
    (repo / "backend/attention.py").write_text((repo / "backend/attention.py").read_text() + "\n# local edit\n")
    with pytest.raises(SystemExit):
        patcher.revert(force=False)
    assert patcher.revert(force=True) is True
    assert {f: (repo / f).read_bytes() for f in before} == before

@pytest.mark.parametrize("name", [None, "turbo", "native24", "native24_pure"])
def test_cli_activates_preset(tmp_path, name, monkeypatch):
    _synthetic_comfyui_repo(tmp_path)
    argv = ["rld-magi2-patch", "--repo", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + (["--preset", name] if name else []))
    main()
    namespace = {}
    exec((tmp_path / "backend/pipeline.py").read_text(), namespace)
    cfg = namespace["_rld_config"]
    assert cfg == load_preset(name or "turbo")
    assert namespace["sample_latents"](steps=6)["fps"] == cfg.native_fps
    with pytest.raises(ValueError):
        namespace["sample_latents"](steps=5)
    disable()
