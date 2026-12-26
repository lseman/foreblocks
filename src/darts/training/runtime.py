"""CUDA optimizer switches and optional crash tracing."""

from __future__ import annotations

import contextlib
import faulthandler
import os
import sys
import time

import torch


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _use_fused_optimizers(device: str) -> bool:
    # Use fused Adam/AdamW on CUDA by default. Keep an escape hatch for unusual
    # PyTorch/driver combinations where the native fused kernels misbehave.
    return device.startswith("cuda") and not _env_flag(
        "FORE_DARTS_DISABLE_FUSED_OPTIMIZERS"
    )


def _debug_crash_enabled() -> bool:
    return _env_flag("FORE_DARTS_DEBUG_CRASH")


def _enable_fatal_signal_tracebacks() -> None:
    if _debug_crash_enabled() and not faulthandler.is_enabled():
        faulthandler.enable(file=sys.stderr, all_threads=True)


@contextlib.contextmanager
def _crash_trace(stage: str, device: str = "cpu"):
    if not _debug_crash_enabled():
        yield
        return

    print(f"[DARTS-CRASH-TRACE] >> {stage}", flush=True)
    t0 = time.perf_counter()
    try:
        yield
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        dt = time.perf_counter() - t0
        print(f"[DARTS-CRASH-TRACE] << {stage} ({dt:.3f}s)", flush=True)
