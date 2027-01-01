"""Offline tests for GPU RIFE 4.25 Lite wrapper, 0.00 ms AAC copy muxer, and tail caches."""
from __future__ import annotations

import functools
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from rld_magi2_turbo import rife_gpu, tail
from rld_magi2_turbo.clock import Clock


def test_frame_plan_12p5_and_14_and_invalid():
    anchors, tasks = rife_gpu.frame_plan(63, 12.5)
    assert anchors == [j // 2 for j in range(126)]
    assert tasks == [(j * 2 + 1, j, 0.5) for j in range(62)]

    anchors14, tasks14 = rife_gpu.frame_plan(70, 14)
    assert len(anchors14) == 125 and anchors14[-1] == 69
    for j, i, frac in tasks14:
        assert (i + frac) / 14 == pytest.approx(j / 25)

    for n, r in ((1, 12.5), (69, 14), (80, 16)):
        with pytest.raises(ValueError):
            rife_gpu.frame_plan(n, r)


def test_rife_engine_auto_fallback_and_checksum(tmp_path):
    engine = rife_gpu.RifeEngine(tmp_path, mode="auto", device="cpu")
    assert engine.mode == "flow" and "FileNotFound" in (engine.reason or "")
    assert list(tmp_path.iterdir()) == []

    (tmp_path / rife_gpu.ARCH_NAME).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        rife_gpu.ensure_assets(tmp_path, fetch=False)


def test_flow_fallback_still_and_motion():
    still = torch.randint(256, (1, 32, 64, 3), dtype=torch.uint8).repeat(5, 1, 1, 1)
    out, meta = rife_gpu.RifeEngine(mode="flow", device="cpu", batch=3).interpolate(still, rate=12.5)
    assert torch.equal(out, still[0].expand_as(out))
    assert meta["frames"] == 10 and meta["generated"] == 4

    moving = torch.zeros(2, 64, 64, 3, dtype=torch.uint8)
    moving[0, 16:48, 16:32] = 255
    moving[1, 16:48, 24:40] = 255
    y, _ = rife_gpu.RifeEngine(mode="flow", device="cpu").interpolate(moving, rate=12.5)
    assert torch.equal(y[::2], moving) and torch.equal(y[-1], moving[-1])
    assert not torch.equal(y[1], moving[0]) and int(y[1, 32, 22, 0]) == 255


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires ffmpeg/ffprobe")
def test_render_mp4_zero_drift_and_lossless_aac_copy(tmp_path):
    clock = Clock.plan(12.5, 5.0)
    audio = {"waveform": torch.randn(1, 2, 230_000) * 0.01, "sample_rate": 44100}
    frames = torch.rand(65, 32, 64, 3)
    out_path = tmp_path / "demo_25fps.mp4"
    engine = rife_gpu.RifeEngine(mode="flow", device="cpu")
    rec = rife_gpu.render_mp4(frames, audio, clock, out_path, engine=engine, codec="libx264", keep_native=True)
    assert rec["native"]["aac_sha256"] == rec["mux"]["aac_sha256"]
    assert rec["mux"]["delta_ms"] == 0.0
    assert rec["mux"]["frames"] == 126
    assert rec["mux"]["sample_rate"] == 48000
    assert rec["mux"]["fps"] == 25.0
    with pytest.raises(ValueError):
        rife_gpu.probe_mp4(out_path, 25, 125)
    with pytest.raises(FileExistsError):
        rife_gpu.mux_with_audio_copy(frames.mul(255).byte(), 25, out_path, out_path, codec="libx264")


def test_tail_reference_cache_and_resident_decoders(tmp_path):
    tail._REFS.clear()
    tail._MODELS.clear()
    tail.STATS.update(ref_hits=0, ref_misses=0)

    img, vae = tmp_path / "ref.png", tmp_path / "vae.bin"
    img.write_bytes(b"v1")
    vae.write_bytes(b"vae")
    calls = []

    def encode(references, vae_path, audio_decoder_path, code_dir, audio_stats_override=""):
        return {
            "ref_images": [torch.tensor([len(calls)])],
            "ref_videos": [],
            "ref_audios": [],
            "audio_parents": [],
            "groups": references["groups"],
        }

    @functools.wraps(encode)
    def counted(*a, **k):
        calls.append(1)
        return encode(*a, **k)

    cached = tail.cached_references(counted)
    first = cached({"groups": [{"image_path": str(img)}]}, vae, None, tmp_path)
    first["ref_images"].append("mutated_by_caller")
    copy_img = tmp_path / "ref_copy.png"
    copy_img.write_bytes(b"v1")
    second = cached({"groups": [{"image_path": str(copy_img)}]}, vae, None, tmp_path)
    assert len(calls) == 1 and len(second["ref_images"]) == 1
    assert second["groups"][0]["image_path"] == str(copy_img)

    img.write_bytes(b"v2")
    cached({"groups": [{"image_path": str(img)}]}, vae, None, tmp_path)
    assert len(calls) == 2 and tail.STATS == {"ref_hits": 1, "ref_misses": 2}

    built = []
    loader = tail.resident(lambda p, dev: built.append(p) or object())
    assert loader("a", "cpu") is loader("a", "cpu")
    assert loader("b", "cpu") is not loader("a", "cpu")
    tail.release()
    loader("a", "cpu")
    assert built == ["a", "b", "a"]


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires ffmpeg/ffprobe")
def test_tail_save_mp4_exact_duration(tmp_path):
    n, h, w = 81, 64, 48
    frames = torch.rand(n, h, w, 3)
    wave = torch.sin(torch.arange(223_256) * 0.05).repeat(2, 1)[None] * 0.25
    out = tmp_path / "out.mp4"
    rec = tail.save_mp4(frames, {"waveform": wave, "sample_rate": 44100}, 16.0, 80, out, encoder="x264")
    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out)],
            capture_output=True,
            check=True,
        ).stdout
    )
    video, audio = sorted(probe["streams"], key=lambda s: s["codec_type"], reverse=True)
    assert int(video["nb_read_frames"]) == 80 and float(video["duration"]) == pytest.approx(5.0)
    assert audio["sample_rate"] == "48000" and rec["encoder"] == "x264"


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires ffmpeg/ffprobe")
@pytest.mark.parametrize("name", ["native24", "native24_pure", "native24_fast"])
def test_native_delivery_without_interpolation(tmp_path, name):
    from rld_magi2_turbo import load_preset

    cfg = load_preset(name)
    frames = torch.rand(cfg.clock.native_frames, 32, 64, 3)
    audio = {"waveform": torch.zeros(1, 2, cfg.clock.samples(44100)), "sample_rate": 44100}
    record = cfg.render(frames, audio, tmp_path / "native.mp4", codec="libx264", keep_native=True)
    assert "interp" not in record and "native" not in record
    mux = record["mux"]
    assert (mux["fps"], mux["frames"], mux["sample_rate"], mux["delta_ms"]) == (24, 120, 48000, 0)
