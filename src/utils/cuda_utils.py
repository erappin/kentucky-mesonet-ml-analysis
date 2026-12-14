"""
cuda_utils.py
=============

Drop-in replacement for ``src/utils/metal_utils.py`` on the LINUX SERVER
port of the pipeline.

The Mac version configured a single Apple Silicon device through PyTorch
MPS (and a parallel MLX runtime for the diffusion sampler). This module
configures the System76 Eland Pro: two NVIDIA RTX A6000 GPUs (48 GB
each, Ampere sm_86) on a dual-EPYC-9754 host with 1 TB of DDR5.

Public API (kept identical to ``metal_utils.py`` so callers do not need
to change):

    configure_metal_environment(cfg)   -> dict   # legacy name, still works
    configure_device_environment(cfg)  -> dict   # preferred new name
    get_device(rank: int = 0)          -> torch.device
    log_memory(tag: str)               -> None
    is_main_process()                  -> bool

Distributed-training helpers (new, CUDA-only):

    setup_ddp()    -> (rank, world_size, local_rank, device)
    cleanup_ddp()
    ddp_barrier()
    on_main_only(fn)
    distribute_tiles(tiles, rank, world_size) -> list

Threading and library tuning is set BEFORE any heavy import in the
calling code, so this module should be imported first.
"""

from __future__ import annotations

import functools
import logging
import os
import socket
from contextlib import contextmanager
from typing import Any, Iterable, Sequence

log = logging.getLogger(__name__)


# =====================================================================
#  Threading / OpenMP
# =====================================================================
#
# The EPYC 9754 has 128 physical cores per socket, 256 across the two
# sockets (SMT off recommended for ML; with SMT on you get 512 logical
# threads but throughput on dense linear algebra suffers).
#
# We use the following budget per pipeline stage:
#
#   * 2 DDP workers, one per GPU. Each worker pins itself to one
#     NUMA node (one CPU socket) for memory locality. That gives us
#     128 cores per DDP worker.
#   * Of those 128, OpenMP/MKL get 64 for BLAS, leaving 64 for the
#     DataLoader, augmentation, and the geospatial stack.
#   * LightGBM (run separately, not inside DDP) gets the full 256
#     cores with `n_jobs=-1`.
#
# These can be overridden in config/config_linux.yaml under `hardware:`.

_DEFAULT_THREAD_BUDGET = {
    "OMP_NUM_THREADS":  "64",
    "MKL_NUM_THREADS":  "64",
    "OPENBLAS_NUM_THREADS": "64",
    "NUMEXPR_NUM_THREADS":  "64",
    "NUMBA_NUM_THREADS":    "64",
    "VECLIB_MAXIMUM_THREADS": "64",   # harmless on Linux; left for parity
    # NCCL — let it pick the best topology automatically. Setting these
    # explicitly only helps on multi-node, which we don't have here.
    # "NCCL_P2P_LEVEL": "NVL",         # use NVLink first if cards are bridged
    # "NCCL_DEBUG": "WARN",            # uncomment when debugging collectives
}


# =====================================================================
#  Environment configuration
# =====================================================================

def configure_device_environment(cfg: Any | None = None) -> dict:
    """Set thread caps, CUDA env vars, and PyTorch numerical knobs.

    Must be called once at process start, BEFORE any `import torch`
    that would actually touch the device. Safe to call multiple times;
    later calls just refresh the env vars.

    Parameters
    ----------
    cfg
        OmegaConf / dict-like config object. The following keys are
        consulted under ``hardware:`` (all optional, defaults shown):

            omp_threads:                  64
            cuda_alloc_max_split_mb:      512   # PYTORCH_CUDA_ALLOC_CONF
            cuda_alloc_expandable_segments: true
            tf32_matmul:                  true
            tf32_cudnn:                   true
            cudnn_benchmark:              true
            cudnn_deterministic:          false
            float32_matmul_precision:     "high"   # "highest" | "high" | "medium"
            nccl_debug:                   ""       # "INFO" | "WARN" | ""

    Returns
    -------
    dict
        Summary of what was applied. Logged at INFO level.
    """
    # ----- Pull values out of the config (with defaults) -----
    if cfg is None:
        hw = {}
    else:
        # Support both dict-like and OmegaConf
        try:
            hw = cfg.hardware
        except AttributeError:
            hw = cfg.get("hardware", {}) if hasattr(cfg, "get") else {}
        try:
            hw = dict(hw)
        except Exception:
            pass

    omp_n               = int(hw.get("omp_threads", 64))
    alloc_max_split_mb  = int(hw.get("cuda_alloc_max_split_mb", 512))
    alloc_expandable    = bool(hw.get("cuda_alloc_expandable_segments", True))
    tf32_matmul         = bool(hw.get("tf32_matmul", True))
    tf32_cudnn          = bool(hw.get("tf32_cudnn", True))
    cudnn_benchmark     = bool(hw.get("cudnn_benchmark", True))
    cudnn_deterministic = bool(hw.get("cudnn_deterministic", False))
    f32_precision       = str(hw.get("float32_matmul_precision", "high"))
    nccl_debug          = str(hw.get("nccl_debug", ""))

    # ----- Threading env vars -----
    thread_env = dict(_DEFAULT_THREAD_BUDGET)
    for k in thread_env:
        thread_env[k] = str(omp_n)
    for k, v in thread_env.items():
        os.environ.setdefault(k, v)

    # ----- CUDA allocator caps & fragmentation policy -----
    # `expandable_segments:True` is a big win on long training runs with
    # variable-size tensors (tile size jitter, ragged station batches).
    alloc_parts = [f"max_split_size_mb:{alloc_max_split_mb}"]
    if alloc_expandable:
        alloc_parts.append("expandable_segments:True")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ",".join(alloc_parts))

    # NCCL debug (off by default; useful when troubleshooting DDP hangs)
    if nccl_debug:
        os.environ["NCCL_DEBUG"] = nccl_debug

    # Tell NCCL where to checkpoint async error state — keeps stack
    # traces readable when a collective fails partway through training.
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    # ----- PyTorch numerical settings -----
    # Imports are deferred so this module is importable when torch
    # isn't installed (e.g. in lightweight CLI scripts).
    import torch
    if tf32_matmul:
        torch.backends.cuda.matmul.allow_tf32 = True
    if tf32_cudnn:
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark    = cudnn_benchmark
    torch.backends.cudnn.deterministic = cudnn_deterministic
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(f32_precision)

    summary = {
        "omp_threads":           omp_n,
        "alloc":                 os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "tf32_matmul":           tf32_matmul,
        "tf32_cudnn":            tf32_cudnn,
        "cudnn_benchmark":       cudnn_benchmark,
        "cudnn_deterministic":   cudnn_deterministic,
        "f32_matmul_precision":  f32_precision,
        "cuda_available":        torch.cuda.is_available(),
        "device_count":          torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    log.info("CUDA environment configured: %s", summary)
    return summary


# Backwards-compatible alias so existing imports of `configure_metal_environment`
# from the M4 code path keep working without edits.
configure_metal_environment = configure_device_environment


# =====================================================================
#  Device resolution
# =====================================================================

def get_device(rank: int | None = None):
    """Return the torch.device this process should use.

    * In a DDP worker: returns `cuda:LOCAL_RANK`.
    * Single-process inference: returns `cuda:0` if available, else CPU.
    * `rank` argument overrides both for ad-hoc cross-GPU tile work.
    """
    import torch
    if rank is not None:
        return torch.device(f"cuda:{rank}")
    local_rank_env = os.environ.get("LOCAL_RANK")
    if local_rank_env is not None:
        return torch.device(f"cuda:{int(local_rank_env)}")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# =====================================================================
#  Memory logging
# =====================================================================

_step_counter = 0

def log_memory(tag: str = "", every: int = 24) -> None:
    """Log per-GPU memory usage every `every` calls.

    Matches the signature of the M4 version, where memory was reported
    every 24 inference steps. On a multi-GPU run this iterates over all
    visible CUDA devices and reports each.
    """
    global _step_counter
    _step_counter += 1
    if _step_counter % every != 0:
        return
    import torch
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / (1024**3)
        reserv = torch.cuda.memory_reserved(i)  / (1024**3)
        peak   = torch.cuda.max_memory_allocated(i) / (1024**3)
        log.info("[mem %-12s GPU%d] alloc=%.2f GB  reserved=%.2f GB  peak=%.2f GB",
                 tag, i, alloc, reserv, peak)


# =====================================================================
#  DDP helpers
# =====================================================================

def setup_ddp(backend: str = "nccl"):
    """Initialize the process group on torchrun-spawned workers.

    Expected environment (set automatically by `torchrun`):
        RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT

    Returns
    -------
    (rank, world_size, local_rank, device)
    """
    import torch
    import torch.distributed as dist

    rank       = int(os.environ.get("RANK",       "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            init_method="env://",
        )
        torch.cuda.set_device(local_rank)
        log.info("DDP initialized: rank=%d/%d local_rank=%d host=%s",
                 rank, world_size, local_rank, socket.gethostname())
    else:
        # Single-process run; just pick GPU 0
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device


def cleanup_ddp() -> None:
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()


def ddp_barrier() -> None:
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def on_main_only(fn):
    """Decorator: only run `fn` on rank 0; return None on other ranks."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if is_main_process():
            return fn(*args, **kwargs)
        return None
    return wrapped


# =====================================================================
#  Tile sharding (inference)
# =====================================================================

def distribute_tiles(
    tiles: Sequence[Any],
    rank: int | None = None,
    world_size: int | None = None,
) -> list:
    """Statically partition a list of inference tiles across DDP ranks.

    Used by `src/inference/interpolate.py` so each GPU works on a
    disjoint set of spatial tiles. Returns the SLICE that this rank
    should process. The result of each rank is gathered back to rank 0
    by the inference driver.
    """
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return list(tiles)
    return [t for i, t in enumerate(tiles) if i % world_size == rank]


# =====================================================================
#  NVML helpers (for the sanity report / live monitoring)
# =====================================================================

def gpu_status() -> list[dict]:
    """Return a list of dicts with per-GPU utilization, memory, temp.

    Uses the NVIDIA Management Library via `pynvml`. Returns an empty
    list if the library is not available or no GPUs are visible.
    """
    try:
        import pynvml
    except ImportError:
        return []
    try:
        pynvml.nvmlInit()
    except Exception:
        return []
    out = []
    try:
        n = pynvml.nvmlDeviceGetCount()
        for i in range(n):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name  = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            mem   = pynvml.nvmlDeviceGetMemoryInfo(h)
            util  = pynvml.nvmlDeviceGetUtilizationRates(h)
            temp  = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            out.append({
                "index": i, "name": name,
                "mem_used_gb":  mem.used  / (1024**3),
                "mem_total_gb": mem.total / (1024**3),
                "util_pct":     util.gpu,
                "temp_c":       temp,
            })
    finally:
        pynvml.nvmlShutdown()
    return out


@contextmanager
def cuda_timer(label: str = "block"):
    """Context manager that prints elapsed CUDA time, synced properly."""
    import torch
    if not torch.cuda.is_available():
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    torch.cuda.synchronize()
    log.info("[cuda_timer %s] %.2f ms", label, start.elapsed_time(end))


__all__ = [
    "configure_device_environment",
    "configure_metal_environment",   # alias for M4-era callers
    "get_device",
    "log_memory",
    "is_main_process",
    "on_main_only",
    "setup_ddp",
    "cleanup_ddp",
    "ddp_barrier",
    "distribute_tiles",
    "gpu_status",
    "cuda_timer",
]
