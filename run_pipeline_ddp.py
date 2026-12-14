#!/usr/bin/env python
"""
run_pipeline_ddp.py
===================

Top-level CLI for the LINUX SERVER port. Mirrors the structure of
``scripts/run_pipeline.py`` from the M4 project, but every command that
involved Metal/MLX is now CUDA-aware and DDP-launched.

Usage (typical):

    # Single-process commands (ingest, QC, feature build) — no torchrun
    python scripts/run_pipeline_ddp.py ingest
    python scripts/run_pipeline_ddp.py qc
    python scripts/run_pipeline_ddp.py features

    # Multi-GPU training — torchrun, --nproc_per_node=<n GPUs>
    torchrun --standalone --nproc_per_node=2 \\
        scripts/run_pipeline_ddp.py train model=unet
    torchrun --standalone --nproc_per_node=2 \\
        scripts/run_pipeline_ddp.py train model=diffusion
    torchrun --standalone --nproc_per_node=2 \\
        scripts/run_pipeline_ddp.py train model=csdi

    # Multi-GPU inference (tile-sharded)
    torchrun --standalone --nproc_per_node=2 \\
        scripts/run_pipeline_ddp.py infer year=2025

    # Diagnostic
    python scripts/run_pipeline_ddp.py gpu_status

The actual scientific logic lives in the modules ported from the M4
project (`src/data/`, `src/features/`, `src/training/trainer.py`, etc.).
This script is a thin orchestrator: it loads the merged config, picks
single- vs multi-GPU codepaths, and calls into the existing pipeline.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `import src.*` works whether
# this script is invoked from the repo root or from elsewhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Configure CUDA env BEFORE anything else touches torch.
from src.utils.cuda_utils import (             # noqa: E402
    configure_device_environment,
    is_main_process,
    setup_ddp,
    cleanup_ddp,
    gpu_status,
)


# =====================================================================
#  Config loading
# =====================================================================

def load_config(overlay: str | None = "config_linux"):
    """Load `config/config.yaml` and merge `config/<overlay>.yaml` on top."""
    from omegaconf import OmegaConf
    cfg_dir = ROOT / "config"
    base = OmegaConf.load(cfg_dir / "config.yaml")
    paths = OmegaConf.load(cfg_dir / "paths.yaml") \
        if (cfg_dir / "paths.yaml").exists() else OmegaConf.create({})
    cfg = OmegaConf.merge(base, paths)
    if overlay:
        overlay_path = cfg_dir / f"{overlay}.yaml"
        if overlay_path.exists():
            cfg = OmegaConf.merge(cfg, OmegaConf.load(overlay_path))
    # Allow CLI dotted overrides via the trailing positional args.
    return cfg


def apply_cli_overrides(cfg, overrides: list[str]):
    from omegaconf import OmegaConf
    if not overrides:
        return cfg
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))


# =====================================================================
#  Logging — per-rank file when under torchrun
# =====================================================================

def setup_logging(cfg) -> None:
    rank = int(os.environ.get("RANK", "0"))
    log_dir = Path(cfg.logging.log_dir if "logging" in cfg else "/tmp/mesonet_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    per_rank = bool(getattr(cfg.logging, "per_rank_files", True)) if "logging" in cfg else True
    if per_rank:
        handlers.append(logging.FileHandler(log_dir / f"run_rank{rank}.log"))
    logging.basicConfig(
        level=getattr(logging, str(cfg.logging.level if "logging" in cfg else "INFO")),
        format=fmt, handlers=handlers, force=True,
    )


# =====================================================================
#  Commands
# =====================================================================

def cmd_ingest(cfg):
    """Single-process — read raw mesonet CSVs and write stations.parquet."""
    from src.data.mesonet_loader import ingest_stations
    out = ingest_stations(cfg)
    print(f"Wrote {out}")


def cmd_qc(cfg):
    """Single-process — apply the four QC passes."""
    from src.data.mesonet_loader import apply_qc
    apply_qc(cfg)


def cmd_features(cfg):
    """Single-process — build the feature stack (Polars + xarray)."""
    from src.features.feature_engineering import build_features
    build_features(cfg)


def cmd_train(cfg):
    """Multi-GPU — DDP training entry point.

    Dispatches on `cfg.model` (or the `model=` CLI override) to:
      * U-Net           -> src/training/trainer_ddp.train_ddp
      * Diffusion       -> src/training/trainer_ddp.train_ddp
      * CSDI gap filler -> src/training/trainer_ddp.train_ddp
      * LightGBM        -> src/training/trainer_lightgbm.train  (single-process)
    """
    target = str(cfg.get("model", "unet")).lower()

    if target == "lightgbm":
        # CPU only, all 256 cores — no DDP, no torchrun needed.
        from src.training.trainer_lightgbm import train_lightgbm
        train_lightgbm(cfg)
        return

    # All neural models go through DDP.
    from src.training.trainer_ddp import train_ddp
    if target in ("unet", "attention_unet"):
        from src.models.attention_unet import build_unet
        from src.training.tasks import build_unet_task
        model, train_ds, val_ds, loss_fn, opt_fac, sch_fac = build_unet_task(cfg)
    elif target == "diffusion":
        from src.training.tasks import build_diffusion_task
        model, train_ds, val_ds, loss_fn, opt_fac, sch_fac = build_diffusion_task(cfg)
    elif target == "csdi":
        from src.training.tasks import build_csdi_task
        model, train_ds, val_ds, loss_fn, opt_fac, sch_fac = build_csdi_task(cfg)
    else:
        raise SystemExit(f"unknown model: {target}")

    train_ddp(
        cfg, model, train_ds, val_ds, loss_fn,
        optimizer_factory=opt_fac,
        scheduler_factory=sch_fac,
        save_dir=cfg.storage.checkpoint_dir,
        tag=target,
    )


def cmd_infer(cfg):
    """Multi-GPU — tile-sharded inference for the requested year."""
    from src.inference.interpolate import run_inference_ddp
    rank, world, local_rank, device = setup_ddp()
    configure_device_environment(cfg)
    try:
        run_inference_ddp(cfg, rank=rank, world_size=world, device=device)
    finally:
        cleanup_ddp()


def cmd_gpu_status(cfg):
    """Print live GPU utilization once and exit."""
    for s in gpu_status():
        print(f"GPU {s['index']:>2}  {s['name']:25s}  "
              f"{s['util_pct']:>3d}%  "
              f"{s['mem_used_gb']:5.1f}/{s['mem_total_gb']:5.1f} GB  "
              f"{s['temp_c']:>3d}°C")


COMMANDS = {
    "ingest":     cmd_ingest,
    "qc":         cmd_qc,
    "features":   cmd_features,
    "train":      cmd_train,
    "infer":      cmd_infer,
    "gpu_status": cmd_gpu_status,
}


# =====================================================================
#  Entry
# =====================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=sorted(COMMANDS.keys()))
    ap.add_argument("--config-name", default="config_linux",
                    help="Overlay config file under config/ (without .yaml)")
    ap.add_argument("overrides", nargs="*",
                    help="Dotted overrides, e.g. training.epochs=5")
    args = ap.parse_args()

    cfg = load_config(overlay=args.config_name)
    cfg = apply_cli_overrides(cfg, args.overrides)
    setup_logging(cfg)
    configure_device_environment(cfg)

    if is_main_process():
        logging.info("Command: %s   overlay: %s", args.command, args.config_name)

    COMMANDS[args.command](cfg)


if __name__ == "__main__":
    main()
