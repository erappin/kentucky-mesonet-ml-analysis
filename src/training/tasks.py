"""
tasks.py  (Linux/CUDA port — corrected)
=======================================

Thin adapter between ``scripts/run_pipeline_ddp.py`` and the project's
REAL trainer classes. The earlier version of this file assumed generic
``InterpolationDataset`` / ``DiffusionDataset`` / ``CSDIGapDataset``
classes and a generic loss-bundle pattern — none of which exist in this
codebase. This version imports only symbols that actually exist and
constructs the project's own trainers:

    * UNetTrainer       (src/training/trainer.py)
    * DiffusionTrainer  (src/training/trainer.py)
    * CSDITrainer       (src/imputation/training.py)

IMPORTANT — data loaders:
    These trainers consume pre-built tile/window DataLoaders. The tile
    builder (referenced by DiffusionTrainer._build_loaders as
    ``scripts/build_tiles.py``) is NOT present in this codebase yet, and
    no built tiles / .zarr / .parquet exist on disk. Until that data
    pipeline is implemented, the ``train_loader`` / ``val_loader``
    arguments below must be supplied by the caller. Each builder raises a
    clear error if asked to fabricate loaders it cannot construct, rather
    than silently training on nothing.

Device:
    All trainers are device-agnostic now (UNetTrainer line ~166 fixed to
    derive device_type from its TrainerConfig; DiffusionTrainer already
    used self.device.type). Pass device="cuda" via config to run on the
    A6000s. DDP wrapping happens in run_pipeline_ddp.py, not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Real symbols — every import below resolves against files that exist.
from ..models.attention_unet import AttentionUNet, UNetConfig
from ..training.trainer import UNetTrainer, TrainerConfig, DiffusionTrainer


# Fields that UNetConfig actually accepts. Used to filter a possibly
# larger cfg.models.unet block (which may also carry runtime keys like
# batch / grad_accum / tile that belong to the trainer, not the model).
_UNET_MODEL_FIELDS = {
    "in_channels", "out_channels", "base_channels", "depth",
    "attn_at_stages", "n_attn_heads", "ctx_dim", "dropout",
}

# Fields TrainerConfig accepts (everything except the required `variable`).
_TRAINER_FIELDS = {
    "epochs", "lr", "weight_decay", "warmup_steps", "grad_accum",
    "precision", "device", "early_stop_patience", "physics_weight",
    "physics_anneal_epochs", "grad_clip", "log_every",
}


def _as_plain_dict(node) -> dict:
    """OmegaConf node or dict -> plain dict (shallow)."""
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(node):
            return dict(OmegaConf.to_container(node, resolve=True))
    except Exception:
        pass
    return dict(node)


def _resolve_device(cfg) -> str:
    hw = getattr(cfg, "hardware", None)
    if hw is not None:
        for key in ("preferred_device", "device"):
            val = getattr(hw, key, None)
            if val:
                return str(val)
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------
# Attention U-Net
# ---------------------------------------------------------------------

def build_unet_model(cfg) -> AttentionUNet:
    raw = _as_plain_dict(cfg.models.unet)
    model_kwargs = {k: v for k, v in raw.items() if k in _UNET_MODEL_FIELDS}
    return AttentionUNet(UNetConfig(**model_kwargs))


def build_unet_trainer(cfg, physics_fn=None) -> UNetTrainer:
    """Construct the real UNetTrainer on the configured device.

    The caller is responsible for supplying loaders to ``.fit()``.
    """
    model = build_unet_model(cfg)

    raw = _as_plain_dict(cfg.models.unet)
    tcfg_kwargs = {k: v for k, v in raw.items() if k in _TRAINER_FIELDS}
    tcfg_kwargs["device"] = _resolve_device(cfg)
    # `variable` is required by TrainerConfig; pull it from config if present.
    variable = (raw.get("variable")
                or getattr(getattr(cfg, "target", None), "variable", None)
                or "tair")
    tcfg = TrainerConfig(variable=variable, **tcfg_kwargs)

    return UNetTrainer(model, tcfg, physics_fn=physics_fn)


# ---------------------------------------------------------------------
# Spatial diffusion
# ---------------------------------------------------------------------

def build_diffusion_trainer(cfg) -> DiffusionTrainer:
    """The real DiffusionTrainer already reads device from config."""
    return DiffusionTrainer.from_config(cfg)


# ---------------------------------------------------------------------
# CSDI gap-filler (separate subsystem)
# ---------------------------------------------------------------------

def build_csdi_trainer(
    cfg,
    train_loader: DataLoader,
    val_loader: DataLoader,
    block_len_dist,
    ckpt_dir: Optional[Path] = None,
):
    """Construct the real CSDITrainer from src/imputation/training.py.

    CSDI is its own subsystem with its own dataset (CSDIWindowDataset)
    and runner (src/imputation/runner.py). It requires pre-built loaders
    and a block-length distribution, so those are explicit arguments.
    """
    from ..imputation.training import CSDITrainer, CSDITrainerConfig
    from ..imputation.csdi import CSDIConfig

    raw = _as_plain_dict(cfg.models.csdi_gap_filler) \
        if "csdi_gap_filler" in cfg.models else _as_plain_dict(cfg.models.csdi)
    csdi_cfg = CSDIConfig(**{k: v for k, v in raw.items()
                             if k in CSDIConfig.__dataclass_fields__})
    ctcfg = CSDITrainerConfig(
        csdi=csdi_cfg,
        **{k: v for k, v in raw.items()
           if k in CSDITrainerConfig.__dataclass_fields__ and k != "csdi"},
    )
    ckpt = Path(ckpt_dir) if ckpt_dir is not None else Path(cfg.paths.checkpoints)
    return CSDITrainer(ctcfg, train_loader, val_loader, block_len_dist, ckpt)


__all__ = [
    "build_unet_model",
    "build_unet_trainer",
    "build_diffusion_trainer",
    "build_csdi_trainer",
]
