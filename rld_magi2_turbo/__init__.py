"""RLD Research zero-training acceleration stack for single-GPU MAGI-2 (482B) inference.

Public surface:
  - ``enable()`` / ``disable()`` / ``load_preset()`` in ``rld_magi2_turbo.apply``
  - ``Clock`` in ``rld_magi2_turbo.clock``
  - ``Schedule`` / ``sink_block_interval()`` in ``rld_magi2_turbo.schedule``
  - ``RifeEngine`` / ``render_mp4()`` in ``rld_magi2_turbo.rife_gpu``
  - ``kernels`` subpackage containing SM120 Triton kernels and zero-sync MoE runtime
"""
from __future__ import annotations

from .clock import Clock
from .schedule import GRIDS, SCHEDULE_PROFILES, Schedule, sink_block_interval

__version__ = "0.3.0"

from .apply import TurboConfig, disable, enable, load_preset  # noqa: E402

__all__ = [
    "__version__",
    "Clock",
    "GRIDS",
    "SCHEDULE_PROFILES",
    "Schedule",
    "TurboConfig",
    "disable",
    "enable",
    "load_preset",
    "sink_block_interval",
]
