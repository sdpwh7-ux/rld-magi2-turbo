"""Pytest bootstrap: install the CPU Triton interpreter before importing kernel modules."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
for p in (str(TESTS_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fake_triton  # noqa: E402

fake_triton.install()

import torch  # noqa: E402

torch.set_num_threads(1)

from rld_magi2_turbo.kernels import ops, step_dispatch  # noqa: E402

ops.ALLOW_CPU_KERNELS = True


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if not k.startswith(("RLD_MAGI2_", "W4_"))})
    monkeypatch.setattr(ops, "_FAILED", set())
    monkeypatch.setattr(ops, "_TOLD", set())
    step_dispatch._step.set(0)
    return monkeypatch
