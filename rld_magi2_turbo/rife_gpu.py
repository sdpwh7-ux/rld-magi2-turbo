"""GPU RIFE 4.25 Lite 2x frame interpolation (12.5 -> 25 fps) with lossless 48 kHz AAC copy.

All outputs are verified via ffprobe for exact frame count, presentation timestamps,
48 kHz stereo AAC integrity (SHA-256 bit-identical copy), and 0.00 ms A/V sync.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import urllib.request
from fractions import Fraction
from pathlib import Path

from .clock import Clock

REV = "3488617283db7c428a83ba4a19382285da698b6a"
BASE_URL = f"https://raw.githubusercontent.com/HolyWu/vs-rife/{REV}/vsrife/"
WEIGHT_NAME = "flownet_v4.25.lite.pkl"
ARCH_NAME = "IFNet_HDv3_v4_25_lite.py"
SOURCES: dict[str, str] = {
    ARCH_NAME: "ed017cc4dca920050f1a24a7efbf42eaf3c9647cc0094aacdf52e64c7b1be77e",
    "warplayer.py": "f17b5aea73676c059b4c155852217c954d5b4eb19cc08eff40b43edd6055ab73",
    WEIGHT_NAME: "81cdba223fe72a120130cc8552e5d2ecac824259d406f0c15323b3decf96b8b1",
}
DEFAULT_ROOT = Path(os.getenv("RLD_RIFE_DIR", os.path.expanduser("~/.cache/rld-magi2-turbo/rife425lite")))


def ensure_assets(root: str | Path, fetch: bool = False) -> Path:
    """Verify SHA-256 checksums of pinned RIFE 4.25 Lite files; optionally download."""
    root = Path(root)
    if fetch:
        root.mkdir(parents=True, exist_ok=True)
    for name, expected_sha in SOURCES.items():
        path = root / name
        if fetch and not path.exists():
            url = (
                "https://github.com/HolyWu/vs-rife/releases/download/model/"
                if name == WEIGHT_NAME
                else BASE_URL
            ) + name
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read(64 << 20)
            if hashlib.sha256(data).hexdigest() != expected_sha:
                raise ValueError(f"checksum mismatch on download for {name}")
            with path.open("xb") as f:
                f.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"checksum mismatch for {path}")
    return root


def load_rife_model(root: str | Path, device: str, scale: float = 1.0, fetch: bool = False):
    """Load the pinned IFNet_HDv3_v4_25_lite PyTorch module without VapourSynth dependencies."""
    import torch

    root = ensure_assets(root, fetch=fetch)
    pkg = "_rld_rife425"
    modules: dict[str, types.ModuleType] = {}
    try:
        for name in ("warplayer.py", ARCH_NAME):
            mod = types.ModuleType(f"{pkg}.{Path(name).stem}")
            mod.__package__ = pkg
            modules[mod.__name__] = sys.modules[mod.__name__] = mod
            exec(compile((root / name).read_bytes(), str(root / name), "exec"), mod.__dict__)
        net = mod.IFNet(scale, False)
    finally:
        for name in modules:
            sys.modules.pop(name, None)
    state = torch.load(root / WEIGHT_NAME, map_location="cpu", weights_only=True)
    net.load_state_dict({k: state["module." + k] for k in net.state_dict()}, strict=True)
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    return net.eval().to(device=device, dtype=dtype, memory_format=torch.channels_last)


def frame_plan(num_frames: int, rate: float | Fraction) -> tuple[list[int], list[tuple[int, int, float]]]:
    """Compute anchor frame indices and fractional interpolation tasks to target 25 fps."""
    rate_f = Fraction(str(rate))
    count = num_frames * 25 / rate_f
    if num_frames < 2 or rate_f not in (Fraction(25, 2), Fraction(14, 1)) or count.denominator != 1:
        raise ValueError("source frame count and fps must map to an exact integer 25 fps timeline")
    anchors: list[int] = []
    tasks: list[tuple[int, int, float]] = []
    for j in range(int(count)):
        t = j * rate_f / 25
        i = int(t)
        anchors.append(i)
        if i < num_frames - 1 and t != i:
            tasks.append((j, i, float(t - i)))
    return anchors, tasks


def _base_grid(h: int, w: int, device: str):
    import torch

    y, x = torch.meshgrid(
        torch.linspace(-1, 1, h, device=device),
        torch.linspace(-1, 1, w, device=device),
        indexing="ij",
    )
    return torch.stack((x, y))[None], torch.tensor([(w - 1) / 2, (h - 1) / 2], device=device)


def local_flow_fallback(a, b, t, div, grid):
    """Weight-free block-matching flow fallback (+/-8 px search radius)."""
    import torch
    import torch.nn.functional as F

    h, w = a.shape[-2:]
    x, y = [F.avg_pool2d(v.float().mean(1, keepdim=True), 4) for v in (a, b)]
    ph, pw = x.shape[-2:]
    yp = F.pad(y, (2, 2, 2, 2), mode="replicate")
    shifts = [(0, 0)] + [(i, j) for i in range(-2, 3) for j in range(-2, 3) if i or j]
    err = torch.cat([(yp[:, :, 2 + j : 2 + j + ph, 2 + i : 2 + i + pw] - x).abs() for i, j in shifts], 1)
    lut = torch.tensor(shifts, device=a.device, dtype=torch.float32)
    error = F.avg_pool2d(err, 5, 1, 2, count_include_pad=False) + 0.0005 * lut.abs().sum(1)[None, :, None, None]
    motion = lut[error.argmin(1)].permute(0, 3, 1, 2) * 4
    motion = F.interpolate(motion, (h, w), mode="bilinear", align_corners=False)
    step = torch.where(t <= 0.5, -t, 1 - t)
    pos = grid + step * motion / div[None, :, None, None]
    src = torch.where(t <= 0.5, a, b)
    return F.grid_sample(
        src.float(), pos.permute(0, 2, 3, 1), padding_mode="border", align_corners=True
    ).to(a.dtype)


class RifeEngine:
    """Batched GPU RIFE 4.25 Lite interpolator with optional weight-free fallback."""

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        mode: str = "rife",
        batch: int = 8,
        scale: float = 1.0,
        fetch: bool = False,
        device: str = "cuda",
    ) -> None:
        import torch

        if mode not in ("rife", "flow", "auto") or not 1 <= batch <= 64 or scale not in (0.5, 1.0):
            raise ValueError("invalid mode, batch size, or scale")
        self.device, self.batch, self.scale = device, batch, scale
        self.gpu = str(device).startswith("cuda")
        if self.gpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but not available")
        self.net, self.reason = None, None
        if mode != "flow":
            try:
                self.net = load_rife_model(root, device, scale, fetch)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                if mode != "auto":
                    raise
                self.reason = repr(exc)
        self.mode = "rife" if self.net is not None else "flow"

    def interpolate(self, frames, rate: float = 12.5) -> tuple:
        import torch
        import torch.nn.functional as F

        n, h, w, c = frames.shape
        if c != 3 or min(h, w) < 8 or frames.dtype != torch.uint8:
            raise ValueError("expected NHWC RGB uint8 tensor")
        anchors, tasks = frame_plan(n, rate)
        if self.gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            x = frames.to(self.device)
            out = x.index_select(0, torch.tensor(anchors, device=self.device))
            dtype = torch.float16 if self.gpu else torch.float32
            pad = int(128 / self.scale) if self.net is not None else 4
            x = F.pad(x.permute(0, 3, 1, 2).to(dtype) / 255.0, (0, -w % pad, 0, -h % pad), mode="replicate")
            x = x.contiguous(memory_format=torch.channels_last)
            ph, pw = x.shape[-2:]
            grid, div = _base_grid(ph, pw, self.device)
            if self.net is not None:
                feats = torch.cat([self.net.encode(z) for z in x.split(self.batch)])
            dst, idx, frac = zip(*tasks)
            dst_t = torch.tensor(dst, device=self.device)
            idx_t = torch.tensor(idx, device=self.device)
            ts = torch.tensor(frac, device=self.device, dtype=dtype)[:, None, None, None]
            ok = torch.ones((), device=self.device, dtype=torch.bool)
            for i in range(0, len(tasks), self.batch):
                part = slice(i, i + self.batch)
                left = idx_t[part]
                right = left + 1
                a, b = x[left], x[right]
                t = ts[part]
                if self.net is not None:
                    mid = self.net(a, b, t.expand(-1, 1, ph, pw), div, grid, feats[left], feats[right])
                else:
                    mid = local_flow_fallback(a, b, t, div, grid)
                ok.logical_and_(torch.isfinite(mid).all())
                out.index_copy_(
                    0,
                    dst_t[part],
                    mid[:, :, :h, :w].permute(0, 2, 3, 1).mul(255.0).round().clamp(0, 255).byte(),
                )
            if not bool(ok):
                raise RuntimeError("non-finite values in interpolated frames")
            result = out.cpu().contiguous()
        elapsed = time.perf_counter() - start
        return result, dict(
            mode=self.mode,
            reason=self.reason,
            frames=len(result),
            generated=len(tasks),
            batch=self.batch,
            scale=self.scale,
            interp_s=elapsed,
            under_600ms=self.gpu and elapsed < 0.6,
            under_1s=self.gpu and elapsed < 1.0,
        )


def _run_pipe(*cmd, data=None) -> bytes:
    proc = subprocess.run([str(x) for x in cmd], input=data, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1200:])
    return proc.stdout


def probe_mp4(path: str | Path, rate: float | Fraction, expected_frames: int) -> dict:
    """Verify exact frame count, CFR presentation timestamps, and 0.00 ms 48 kHz stereo AAC alignment."""
    meta = json.loads(
        _run_pipe(
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_packets",
            "-show_entries",
            "packet=stream_index,pts,duration",
            "-of",
            "json",
            path,
        )
    )
    streams = {s["codec_type"]: s for s in meta["streams"]}
    v, a = streams["video"], streams["audio"]
    period = 1 / Fraction(str(rate))
    if len(meta["streams"]) != 2 or Fraction(v["avg_frame_rate"]) != 1 / period:
        raise ValueError("wrong stream count or average frame rate")
    if a["codec_name"] != "aac" or int(a["sample_rate"]) != 48000 or a["channels"] != 2:
        raise ValueError("expected stereo 48 kHz AAC audio stream")
    for s in (a, v):
        if int(s["start_pts"]) or int(s["duration_ts"]) * Fraction(s["time_base"]) != expected_frames * period:
            raise ValueError("audio/video start or duration diverges from target clock")
    pts = sorted(
        int(p["pts"]) * Fraction(v["time_base"])
        for p in meta["packets"]
        if p["stream_index"] == v["index"]
    )
    if pts != [j * period for j in range(expected_frames)]:
        raise ValueError("missing frame or irregular presentation timestamps")
    return dict(
        width=v["width"],
        height=v["height"],
        frames=expected_frames,
        fps=float(rate),
        duration=float(expected_frames * period),
        delta_ms=0.0,
        sample_rate=48000,
    )


def audio_sha256(src: str | Path) -> str:
    """SHA-256 digest of the raw AAC bitstream payload."""
    return hashlib.sha256(
        _run_pipe("ffmpeg", "-v", "error", "-i", src, "-map", "0:a:0", "-c:a", "copy", "-f", "data", "pipe:1")
    ).hexdigest()


def mux_with_audio_copy(frames, rate: float | Fraction, audio_src: str | Path, dst: str | Path, codec: str = "h264_nvenc") -> dict:
    """Encode RGB frames and copy an existing 48 kHz AAC track without re-encoding or truncation."""
    dst_path = Path(dst)
    n, h, w, _ = frames.shape
    if dst_path.exists():
        raise FileExistsError(dst_path)
    opts = (
        ["-preset", "p2", "-cq", "16", "-b:v", "0"]
        if codec == "h264_nvenc"
        else ["-preset", "veryfast", "-threads", "1", "-crf", "16"]
    )
    with tempfile.TemporaryDirectory(dir=dst_path.parent) as root:
        tmp = Path(root) / "mux.mp4"
        _run_pipe(
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            "-i",
            audio_src,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            codec,
            *opts,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movie_timescale",
            "48000",
            tmp,
            data=memoryview(frames.contiguous().numpy()).cast("B"),
        )
        rec = probe_mp4(tmp, rate, n)
        rec["aac_sha256"] = audio_sha256(tmp)
        if rec["aac_sha256"] != audio_sha256(audio_src):
            raise ValueError("AAC bitstream changed during muxing")
        os.link(tmp, dst_path)
    return dict(**rec, path=str(dst_path), codec=codec)


def render_mp4(
    frames,
    audio: dict,
    clock: Clock,
    dst: str | Path,
    engine: RifeEngine | None = None,
    codec: str = "h264_nvenc",
    keep_native: bool = False,
) -> dict:
    """Trim decoded MAGI-2 tensors, encode PCM to 48 kHz AAC once, optionally run GPU RIFE 2x, and mux."""
    import torch

    start = time.perf_counter()
    frames, audio = clock.trim(frames, audio, clock.fps)
    wf = audio["waveform"][0]
    if wf.shape[0] != 2 or not torch.isfinite(wf).all() or not torch.isfinite(frames).all():
        raise ValueError("invalid or non-finite decoder output")
    rgb = frames.mul(255.0).round().clamp(0, 255).byte().cpu()
    record: dict = {}
    with tempfile.TemporaryDirectory(dir=Path(dst).parent) as root:
        track = Path(root) / "audio.m4a"
        _run_pipe(
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-af",
            f"aresample=48000,apad,atrim=end_sample={clock.samples(48000)}",
            "-ar",
            "48000",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movie_timescale",
            "48000",
            track,
            data=wf.T.float().cpu().numpy().tobytes(),
        )
        rate: float | int = clock.fps
        if engine is not None:
            if keep_native:
                record["native"] = mux_with_audio_copy(
                    rgb, rate, track, Path(dst).with_suffix(".native.mp4"), codec
                )
            rgb, record["interp"] = engine.interpolate(rgb, rate)
            rate = 25
        record["mux"] = mux_with_audio_copy(rgb, rate, track, dst, codec)
    record["post_s"] = time.perf_counter() - start
    return record


def convert_mp4_2x(src: str | Path, dst: str | Path, engine: RifeEngine, codec: str = "h264_nvenc") -> dict:
    """Interpolate an existing 12.5 fps (63-frame) MP4 to 25 fps (126-frame) with lossless AAC copy."""
    import torch

    start = time.perf_counter()
    info = probe_mp4(src, 12.5, 63)
    raw = _run_pipe(
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        src,
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    )
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(63, info["height"], info["width"], 3)
    rgb, interp = engine.interpolate(frames)
    return dict(interp=interp, mux=mux_with_audio_copy(rgb, 25, src, dst, codec), post_s=time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU RIFE 4.25 Lite 2x interpolator with lossless AAC copy")
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--mode", choices=["flow", "auto", "rife"], default="rife")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    engine = RifeEngine(args.root, args.mode, args.batch, args.scale, args.fetch)
    print(json.dumps(convert_mp4_2x(args.src, args.dst, engine)))


if __name__ == "__main__":
    main()
