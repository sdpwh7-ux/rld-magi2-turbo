"""Constant frame-rate latent clock alignment for MAGI-2 audio-video generation.

MAGI-2 uses a 4x temporal stride VAE (native latent count T = 1 + ceil((N - 1 - tail) / 4))
paired with a 44.1 kHz EAR audio codec (1024 samples per latent frame). This module aligns
arbitrary native frame rates (e.g., 12.5 fps, 16 fps, 24 fps) to exact output durations and
trims only the VAE overhang so audio and video streams maintain 0.00 ms drift at 48 kHz.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Clock:
    """Exact temporal geometry for one generation request."""

    fps: float
    seconds: float
    frames: int
    native_frames: int
    T: int
    A: int

    @classmethod
    def plan(cls, fps: float, seconds: float) -> "Clock":
        fps, seconds = float(fps), float(seconds)
        if not all(math.isfinite(v) and v > 0 for v in (fps, seconds)):
            raise ValueError("fps and duration must be positive and finite")
        exact = seconds * fps
        if math.isclose(exact, round(exact), abs_tol=1e-6):
            exact = round(exact)
        n = max(1, math.ceil(exact))
        tail = int(fps == 25)
        t_latents = 1 + max(0, math.ceil((n - 1 - tail) / 4))
        raw = 1 + 4 * (t_latents - 1) + tail
        a_latents = math.ceil(raw / fps * 44100 / 1024)
        return cls(fps, seconds, n, raw, t_latents, a_latents)

    @property
    def rate(self) -> Fraction:
        return Fraction(str(self.fps)).limit_denominator(1_000_000)

    def samples(self, sample_rate: int) -> int:
        return round(self.frames * sample_rate / self.rate)

    @property
    def guide_samples(self) -> int:
        n = self.A * 1024
        if n > 31 * 44100:
            raise ValueError(
                "guide audio exceeds native 31 s encoder window; split at a pause"
            )
        return n

    def info(self, width: int, height: int) -> dict:
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError("dimensions must be positive multiples of 16")
        return {
            **asdict(self),
            "duration": float(self.frames / self.rate),
            "samples_44100": self.samples(44100),
            "samples_48000": self.samples(48000),
            "video_tokens": self.T * (width // 16) * (height // 16),
            "shared_seconds": max((1 + 4 * (self.T - 1)) / self.fps, self.A / 43.066),
        }

    def trim(self, frames, audio: dict, fps: float):
        if (
            len(frames) != self.native_frames
            or fps != self.fps
            or audio["sample_rate"] != 44100
        ):
            raise ValueError("unexpected decoder frame count, fps, or EAR sample rate")
        n = self.samples(44100)
        if audio["waveform"].shape[-1] < n:
            raise ValueError("short EAR audio output")
        return frames[: self.frames], {**audio, "waveform": audio["waveform"][..., :n]}
