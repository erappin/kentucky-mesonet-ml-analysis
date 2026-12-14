"""
interpolate_ddp.py
==================

Multi-GPU tile-sharded inference, layered on top of the existing
single-device ``interpolate.py`` from the Mac codebase.

The Mac implementation walks the analysis grid tile-by-tile, runs all
three level-0 models on each tile, blends them with the ridge stacker,
and writes the result to a Zarr store. On the server we do the same
thing, but each tile is dispatched to one of the two GPUs and the
final Zarr is assembled on rank 0.

This file is imported by ``run_pipeline_ddp.py`` when the user invokes
``infer``. It is a *thin wrapper* — the actual model evaluation, the
stacker blend, and the Zarr write all reuse the Mac functions:

    from src.inference.interpolate import (
        load_models,
        evaluate_tile,
        write_tile_to_zarr,
        finalize_zarr_metadata,
        enumerate_analysis_tiles,
    )

If your Mac ``interpolate.py`` exposes those names, this wrapper Just
Works. If it uses different names, the only edits needed are the two
import lines below.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from ..utils.cuda_utils import (
    distribute_tiles,
    is_main_process,
    ddp_barrier,
    log_memory,
)

log = logging.getLogger(__name__)


def run_inference_ddp(cfg: Any, rank: int, world_size: int, device: torch.device) -> Path:
    """Run a full analysis year, tile-sharded across DDP ranks.

    Parameters
    ----------
    cfg
        Merged config (config.yaml + config_linux.yaml + paths.yaml).
    rank, world_size, device
        Set by `cuda_utils.setup_ddp` in the caller.
    """
    # Reuse the Mac functions where possible.
    from .interpolate import (
        load_models,
        evaluate_tile,
        write_tile_to_zarr,
        finalize_zarr_metadata,
        enumerate_analysis_tiles,
    )

    # ---- 1. Load level-0 models on every rank ---------------------
    # Each GPU gets its own copy (~5 GB combined). No sharing needed
    # because they are read-only at inference time.
    models = load_models(cfg, device=device)

    # ---- 2. Enumerate analysis tiles on rank 0 and broadcast ------
    if is_main_process():
        all_tiles = list(enumerate_analysis_tiles(cfg))
        log.info("Total analysis tiles for year %s: %d",
                 cfg.get("year", cfg.cv.test_year), len(all_tiles))
    else:
        all_tiles = None
    if world_size > 1:
        obj = [all_tiles] if rank == 0 else [None]
        dist.broadcast_object_list(obj, src=0)
        all_tiles = obj[0]

    # ---- 3. Each rank takes a stride of the tile list -------------
    my_tiles = distribute_tiles(all_tiles, rank=rank, world_size=world_size)
    log.info("rank %d/%d handling %d/%d tiles",
             rank, world_size, len(my_tiles), len(all_tiles))

    # ---- 4. Evaluate ----------------------------------------------
    zarr_out = Path(cfg.storage.output_dir) / f"analysis_{cfg.get('year', cfg.cv.test_year)}.zarr"
    for i, tile in enumerate(my_tiles):
        result = evaluate_tile(tile, models, cfg, device=device)
        # Multi-process safe: each rank writes its own tiles to the
        # same Zarr; xarray + zarr handle non-overlapping region
        # writes atomically.
        write_tile_to_zarr(zarr_out, tile, result, cfg)
        if i % 20 == 0:
            log_memory(f"infer_tile_{i}")

    ddp_barrier()

    # ---- 5. Finalize metadata on rank 0 ---------------------------
    if is_main_process():
        finalize_zarr_metadata(zarr_out, cfg)
        log.info("Wrote analysis Zarr: %s", zarr_out)
    return zarr_out


__all__ = ["run_inference_ddp"]
