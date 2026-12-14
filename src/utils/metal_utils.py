"""
Hardware utilities for Apple Silicon M4 Max.

Centralizes Metal (MPS) device selection, environment-variable tuning, fallback
logging, and memory-pressure reporting. Keep all hardware-specific knobs in
this module so the rest of the codebase stays portable.

References
----------
- PyTorch MPS backend: https://pytorch.org/docs/stable/notes/mps.html
- MLX framework:       https://github.com/ml-explore/mlx
"""

from __future__ import annotations

import logging
import os
import platform
import warnings
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Environment configuration                                                  #
# --------------------------------------------------------------------------- #
def configure_metal_environment(
    high_watermark_ratio: float = 0.7,
    omp_threads: int = 10,
    mkl_threads: int = 10,
    enable_fallback_logging: bool = True,
) -> None:
    """Set environment variables tuned for the 128 GB M4 Max.

    Parameters
    ----------
    high_watermark_ratio
        Fraction of unified memory PyTorch is allowed to consume before
        triggering OOM (0.7 = ~89 GB of the 128 GB pool). The default of 1.0
        is unsafe when other processes (Finder, IDE, browser) are competing
        for the unified memory.
    omp_threads, mkl_threads
        Number of OpenMP / MKL threads. M4 Max has 12 P-cores + 4 E-cores; we
        leave 2 P-cores free for the OS and PyTorch's own scheduler.
    enable_fallback_logging
        When True, prints a warning every time an op silently falls back from
        MPS to CPU. Very useful during development.
    """
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", str(high_watermark_ratio))
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(omp_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(mkl_threads))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(omp_threads))

    if enable_fallback_logging:
        os.environ.setdefault("PYTORCH_MPS_LOG_FALLBACKS", "1")

    logger.info(
        "Metal env configured: watermark=%.2f, OMP_NUM_THREADS=%d",
        high_watermark_ratio,
        omp_threads,
    )


# --------------------------------------------------------------------------- #
#  Device selection                                                           #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeviceInfo:
    """Lightweight description of the selected compute device."""

    device: torch.device
    backend: str            # "mps", "cuda", or "cpu"
    is_apple_silicon: bool
    autocast_dtype: torch.dtype


def get_device(prefer: str = "mps") -> DeviceInfo:
    """Resolve the best available torch device.

    The M4 Max supports bf16 in hardware on MPS, so we default to that dtype
    for autocast. CUDA path is retained for portability (e.g. running the
    same code on a Linux dev box).
    """
    is_apple = platform.system() == "Darwin" and platform.processor() == "arm"

    if prefer == "mps" and torch.backends.mps.is_available():
        return DeviceInfo(
            device=torch.device("mps"),
            backend="mps",
            is_apple_silicon=is_apple,
            autocast_dtype=torch.bfloat16,
        )
    if prefer == "cuda" and torch.cuda.is_available():
        return DeviceInfo(
            device=torch.device("cuda"),
            backend="cuda",
            is_apple_silicon=False,
            autocast_dtype=torch.bfloat16,
        )

    # Fallback chain: try the other accelerator before settling for CPU.
    if torch.cuda.is_available():
        return DeviceInfo(
            device=torch.device("cuda"),
            backend="cuda",
            is_apple_silicon=False,
            autocast_dtype=torch.bfloat16,
        )
    if torch.backends.mps.is_available():
        return DeviceInfo(
            device=torch.device("mps"),
            backend="mps",
            is_apple_silicon=is_apple,
            autocast_dtype=torch.bfloat16,
        )

    if prefer in {"mps", "cuda"}:
        warnings.warn(
            f"Requested device '{prefer}' is unavailable; falling back to CPU.",
            RuntimeWarning,
        )

    return DeviceInfo(
        device=torch.device("cpu"),
        backend="cpu",
        is_apple_silicon=is_apple,
        autocast_dtype=torch.float32,
    )


# --------------------------------------------------------------------------- #
#  Memory reporting                                                           #
# --------------------------------------------------------------------------- #
def report_memory(tag: str = "", device: Optional[torch.device] = None) -> None:
    """Print current allocator stats. No-op on CPU."""
    if device is None or device.type == "cpu":
        return

    if device.type == "mps":
        try:
            alloc = torch.mps.current_allocated_memory() / 1024**3
            driver = torch.mps.driver_allocated_memory() / 1024**3
            logger.info("[mem %s] allocated=%.2f GB driver=%.2f GB", tag, alloc, driver)
        except AttributeError:
            # Older PyTorch versions did not expose these APIs.
            logger.debug("torch.mps memory APIs unavailable in this build.")
    elif device.type == "cuda":
        alloc = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        logger.info("[mem %s] allocated=%.2f GB reserved=%.2f GB", tag, alloc, reserved)


def empty_cache(device: torch.device) -> None:
    """Release the cached blocks of the allocator back to the OS."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
#  MLX availability check                                                     #
# --------------------------------------------------------------------------- #
def mlx_available() -> bool:
    """Return True if Apple's MLX framework can be imported.

    The diffusion model uses MLX rather than PyTorch-MPS to avoid the per-step
    host/device synchronization overhead that the EDM sampler incurs on MPS.
    """
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False
