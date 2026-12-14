"""
tasks.py
========

Tiny dispatcher used by ``scripts/run_pipeline_ddp.py`` to package up
the six ingredients ``train_ddp`` needs into one call:

    model, train_ds, val_ds, loss_fn, optimizer_factory, scheduler_factory

Each `build_*_task` here is a *bundle*, not a new implementation —
it reaches into the existing Mac modules to construct everything and
returns it in the order the DDP trainer expects.

Adding a new task is two functions: a `loss_fn(model, batch)` and a
`build_*_task(cfg)` that hands back the bundle.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

# These imports reach into the existing Mac codebase. They are
# unchanged by the Linux port — only the runtime layer underneath
# them changed.
from ..models.attention_unet import AttentionUNet, AttentionUNetConfig
from ..models.diffusion       import DiffusionUNet, EDMConfig
from ..models.diffusion_cuda  import edm_loss
from ..models.csdi            import CSDI, CSDIConfig
from ..data.datasets          import (
    InterpolationDataset,
    DiffusionDataset,
    CSDIGapDataset,
)


# ---------------------------------------------------------------------
# Optimizer / scheduler factories (shared)
# ---------------------------------------------------------------------

def _opt_factory(cfg, key: str) -> Callable[[nn.Module], torch.optim.Optimizer]:
    sub = cfg.models[key]
    lr  = float(sub.training.lr if "training" in sub else sub.lr)
    wd  = float(sub.training.weight_decay if "training" in sub else sub.weight_decay)
    def make(model: nn.Module):
        # Note: pass model.parameters(), but model is the DDP-wrapped
        # version by the time train_ddp uses this. AdamW accepts either.
        return torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95),
        )
    return make


def _sched_factory(cfg, key: str):
    sub     = cfg.models[key]
    warmup  = int(sub.training.warmup_steps if "training" in sub else sub.warmup_steps)
    def make(opt, total_steps: int):
        from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR
        # Linear warmup followed by cosine decay.
        def lr_lambda(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item())
        return LambdaLR(opt, lr_lambda=lr_lambda)
    return make


# ---------------------------------------------------------------------
# Attention U-Net task
# ---------------------------------------------------------------------

def _unet_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    """Variable-weighted Huber loss + physics regularizers."""
    pred = model(
        batch["covariates"],
        station_xy=batch["station_xy"],
        station_elev=batch["station_elev"],
        station_value=batch["station_value"],
        station_time=batch["station_time"],
        station_mask=batch["station_mask"],
    )
    huber = torch.nn.functional.huber_loss(
        pred * batch["target_mask"], batch["target"] * batch["target_mask"],
        delta=1.0, reduction="mean",
    )
    # Physics regularizers, identical to the Mac trainer
    reg = batch.get("physics_reg_weight", 0.0)
    if reg > 0 and "physics_reg" in batch:
        huber = huber + reg * batch["physics_reg"](pred)
    return huber


def build_unet_task(cfg):
    ucfg = AttentionUNetConfig(**dict(cfg.models.unet))
    model = AttentionUNet(ucfg)
    train_ds = InterpolationDataset(cfg, split="train")
    val_ds   = InterpolationDataset(cfg, split="val")
    return (
        model, train_ds, val_ds, _unet_loss,
        _opt_factory(cfg, "unet"),
        _sched_factory(cfg, "attention_unet"),
    )


# ---------------------------------------------------------------------
# Diffusion task
# ---------------------------------------------------------------------

def _diffusion_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    edm_cfg = EDMConfig(**model.module.edm_kwargs if hasattr(model, "module")
                        else model.edm_kwargs)
    return edm_loss(
        model.module if hasattr(model, "module") else model,
        clean=batch["clean"],
        condition=batch["condition"],
        station_tokens=batch["station_tokens"],
        station_mask=batch["station_mask"],
        edm_cfg=edm_cfg,
    )


def build_diffusion_task(cfg):
    dcfg = dict(cfg.models.diffusion)
    edm_cfg = EDMConfig(**dcfg["edm"])
    net_kwargs = dict(dcfg["network"])
    model = DiffusionUNet(**net_kwargs)
    # Store the EDM kwargs on the model so the loss can recover them
    # even after DDP wrapping.
    model.edm_kwargs = dict(dcfg["edm"])
    train_ds = DiffusionDataset(cfg, split="train")
    val_ds   = DiffusionDataset(cfg, split="val")
    return (
        model, train_ds, val_ds, _diffusion_loss,
        _opt_factory(cfg, "diffusion"),
        _sched_factory(cfg, "diffusion"),
    )


# ---------------------------------------------------------------------
# CSDI gap-filler task
# ---------------------------------------------------------------------

def _csdi_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    """Negative log-likelihood under the imputed-value Gaussian."""
    out = model(batch["observed_data"], batch["observed_mask"],
                batch["timepoints"])
    # `out` is a dict {mean, logvar, target_mask}
    target = batch["clean_data"]
    mean   = out["mean"]
    logvar = out["logvar"]
    mask   = out["target_mask"]
    nll = 0.5 * (logvar + ((target - mean) ** 2) / logvar.exp())
    return (nll * mask).sum() / mask.sum().clamp_min(1)


def build_csdi_task(cfg):
    ccfg = CSDIConfig(**dict(cfg.models.csdi_gap_filler))
    model = CSDI(ccfg)
    train_ds = CSDIGapDataset(cfg, split="train")
    val_ds   = CSDIGapDataset(cfg, split="val")
    return (
        model, train_ds, val_ds, _csdi_loss,
        _opt_factory(cfg, "csdi_gap_filler"),
        _sched_factory(cfg, "csdi_gap_filler"),
    )


__all__ = ["build_unet_task", "build_diffusion_task", "build_csdi_task"]
