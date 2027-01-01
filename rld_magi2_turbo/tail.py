"""Non-sampler tail acceleration: resident decoders, content-addressed reference cache, one-pass MP4 encode.

None of these helpers alter any pixel or audio sample reaching the encoder.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import subprocess
import tempfile
import threading
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import torch

_MODELS: dict[tuple, object] = {}
_REFS: OrderedDict[str, dict] = OrderedDict()
REFS_KEPT = 32
STATS = {"ref_hits": 0, "ref_misses": 0}


def release() -> None:
    """Release cached resident decoder models."""
    _MODELS.clear()


def _file_key(path) -> str:
    p = Path(path)
    if p.is_dir():
        return str(p.resolve())
    st = p.stat()
    return f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"


def _content_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def references_key(references: dict, vae_path, audio_path, stats: str) -> str:
    """Content-addressed digest of reference media and encoder checkpoint paths."""
    parts = []
    for group in references["groups"]:
        parts.append("|".join(f"{role}={_content_digest(path)}" for role, path in sorted(group.items()) if path))
    parts += [_file_key(p) if p else "-" for p in (vae_path, audio_path, stats)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def cached_references(encode):
    """Wrap ``pipeline.encode_references`` with an LRU content-addressed cache."""
    sig = inspect.signature(encode)

    @functools.wraps(encode)
    def encode_references(*args, **kw):
        call = sig.bind(*args, **kw)
        call.apply_defaults()
        a = call.arguments
        key = references_key(a["references"], a["vae_path"], a["audio_decoder_path"], a["audio_stats_override"])
        if key in _REFS:
            STATS["ref_hits"] += 1
            _REFS.move_to_end(key)
        else:
            STATS["ref_misses"] += 1
            _REFS[key] = encode(*args, **kw)
            while len(_REFS) > REFS_KEPT:
                _REFS.popitem(last=False)
        hit = _REFS[key]
        return {**{k: list(v) for k, v in hit.items() if k != "groups"}, "groups": a["references"]["groups"]}

    return encode_references


def resident(build):
    """Memoize stateless decoder constructors across clips in the same process."""

    @functools.wraps(build)
    def get(*args, **kw):
        key = (build.__module__, build.__qualname__, *map(str, args), *(f"{k}={v}" for k, v in sorted(kw.items())))
        if key not in _MODELS:
            _MODELS[key] = build(*args, **kw)
        return _MODELS[key]

    return get


def install(pipeline, keep_decoders: bool = True, cache_references: bool = True) -> None:
    """Attach resident decoders and reference latent caching to a MAGI-2 pipeline module."""
    if getattr(pipeline, "_rld_tail_installed", False):
        return
    pkg = pipeline.__package__
    import importlib

    ear_vae = importlib.import_module(f"{pkg}.native.ear_vae")
    turbo_vaed = importlib.import_module(f"{pkg}.native.turbo_vaed")
    if keep_decoders:
        turbo_vaed.get_turbo_vaed = resident(turbo_vaed.get_turbo_vaed)
        ear_vae.AudioVAE = resident(ear_vae.AudioVAE)
    if cache_references:
        pipeline.encode_references = cached_references(pipeline.encode_references)
    pipeline._rld_tail_installed = True


X264 = ("-c:v", "libx264", "-preset", "medium", "-crf", "17")
NVENC = ("-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "17", "-b:v", "0", "-spatial-aq", "1")


@functools.lru_cache(maxsize=1)
def nvenc_works(ffmpeg: str = "ffmpeg") -> bool:
    """Probe whether NVENC actually encodes on the current host driver."""
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=black:s=512x896:r=16:d=0.125", *NVENC, "-f", "null", "-"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def save_mp4(
    frames: torch.Tensor,
    audio: dict,
    fps: float,
    count: int,
    out: str | Path,
    encoder: str = "x264",
    ffmpeg: str = "ffmpeg",
) -> dict:
    """Encode ``count`` RGB frames [N, H, W, 3] in [0, 1] and 44.1 kHz audio into an exact-length 48 kHz MP4."""
    if encoder not in ("x264", "nvenc", "auto"):
        raise ValueError(f"unknown encoder {encoder}")
    if len(frames) < count:
        raise ValueError(f"{len(frames)} frames are fewer than requested {count}")
    use = "nvenc" if encoder == "nvenc" or (encoder == "auto" and nvenc_works(ffmpeg)) else "x264"
    rate = Fraction(fps).limit_denominator(1001)
    samples = round(count * 48000 / rate)
    h, w = frames.shape[1:3]
    wave = audio["waveform"][0].float().cpu().contiguous()
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as tmp:
        raw = Path(tmp) / "a.f32"
        raw.write_bytes(wave.T.contiguous().numpy().tobytes())
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-y",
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
            "-f",
            "f32le",
            "-ar",
            str(int(audio["sample_rate"])),
            "-ac",
            str(wave.shape[0]),
            "-i",
            str(raw),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *(NVENC if use == "nvenc" else X264),
            "-pix_fmt",
            "yuv420p",
            "-af",
            f"aresample=48000,apad,atrim=end_sample={samples}",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movie_timescale",
            "48000",
            str(out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as p:
            errors: list[bytes] = []
            reader = threading.Thread(target=lambda: errors.append(p.stderr.read()), daemon=True)
            reader.start()
            try:
                for lo in range(0, count, 16):
                    p.stdin.write(
                        frames[lo : min(lo + 16, count)].clamp(0, 1).mul(255.0).round().byte().cpu().numpy().tobytes()
                    )
                p.stdin.close()
            except BrokenPipeError:
                pass
            code = p.wait()
            reader.join()
        if code:
            raise RuntimeError(f"ffmpeg ({use}) failed: {b''.join(errors).decode(errors='replace')[-800:]}")
    return {"encoder": use, "frames": count, "samples_48000": samples, "bytes": Path(out).stat().st_size}
