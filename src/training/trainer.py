"""
trainer.py
==========

Training loop for the Attention U-Net level-0 model.

Implements the masked-observation training scheme described in
methodology §7.1: at each step a random subset of the stations inside
each training tile is hidden from the model's conditioning input and
used as the supervision target. The remaining stations are passed in
as conditioning. This is what teaches the model to interpolate rather
than to memorize.

Diffusion training has its own loop in train_diffusion.py because the
loss, schedule, and EMA tracking are different enough that sharing a
base class adds more friction than it removes.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------

def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE evaluated only at cells where ``mask`` is True."""
    err = (pred - target) ** 2
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


def quantile_pinball(
    pred: torch.Tensor,            # (B, Q, H, W)
    target: torch.Tensor,          # (B, 1, H, W)
    mask: torch.Tensor,            # (B, 1, H, W)
    quantiles: torch.Tensor,       # (Q,)
) -> torch.Tensor:
    """Pinball loss summed across quantiles, evaluated under ``mask``."""
    diff = target - pred                                       # (B, Q, H, W)
    q = quantiles.view(1, -1, 1, 1)
    loss = torch.maximum(q * diff, (q - 1) * diff)
    loss = loss * mask
    return loss.sum() / (mask.sum() * pred.size(1)).clamp(min=1.0)


def lapse_rate_penalty(
    pred_t: torch.Tensor,          # (B, 1, H, W) predicted temperature
    elevation: torch.Tensor,       # (B, 1, H, W)
    target_lapse_per_km: float = 6.5,
    hpbl_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Soft penalty on departures from a target lapse rate.

    We compute the temperature gradient with respect to elevation by
    spatial finite differences of both fields, then penalize the L2
    distance from the target lapse rate. Optionally gated by an HPBL
    mask so the penalty only fires where the boundary layer is
    well-mixed.
    """
    dt_dy = pred_t[:, :, 1:, :] - pred_t[:, :, :-1, :]
    dz_dy = elevation[:, :, 1:, :] - elevation[:, :, :-1, :]
    dt_dx = pred_t[:, :, :, 1:] - pred_t[:, :, :, :-1]
    dz_dx = elevation[:, :, :, 1:] - elevation[:, :, :, :-1]

    target_y = -(target_lapse_per_km / 1000.0) * dz_dy
    target_x = -(target_lapse_per_km / 1000.0) * dz_dx
    pen = ((dt_dy - target_y) ** 2).mean() + ((dt_dx - target_x) ** 2).mean()
    if hpbl_mask is not None:
        pen = pen * hpbl_mask.mean()
    return pen


def divergence_penalty(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """L2 penalty on the divergence of a 2-D wind field, central diffs."""
    du_dx = u[:, :, :, 1:] - u[:, :, :, :-1]
    dv_dy = v[:, :, 1:, :] - v[:, :, :-1, :]
    # crop so shapes match
    div = du_dx[:, :, :-1, :] + dv_dy[:, :, :, :-1]
    return (div ** 2).mean()


# ---------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------

@dataclass
class TrainerConfig:
    variable: str
    epochs: int = 80
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 1000
    grad_accum: int = 4
    precision: str = "bf16"
    device: str = "mps"
    early_stop_patience: int = 10
    physics_weight: float = 0.05
    physics_anneal_epochs: int = 10
    grad_clip: float = 1.0
    log_every: int = 50


class UNetTrainer:
    """Self-contained training loop with bfloat16 autocast on MPS."""

    def __init__(self, model: nn.Module, cfg: TrainerConfig, physics_fn: Callable | None = None):
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.physics_fn = physics_fn
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        self._step = 0

    # ------------------------------------------------------------
    def _lr_at_step(self, step: int, total: int) -> float:
        if step < self.cfg.warmup_steps:
            return self.cfg.lr * step / max(1, self.cfg.warmup_steps)
        # cosine to lr/10
        prog = (step - self.cfg.warmup_steps) / max(1, total - self.cfg.warmup_steps)
        return self.cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    def _physics_weight_at_epoch(self, epoch: int) -> float:
        if epoch >= self.cfg.physics_anneal_epochs:
            return self.cfg.physics_weight
        return self.cfg.physics_weight * (epoch / self.cfg.physics_anneal_epochs)

    # ------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, ckpt_dir: Path):
        ckpt_dir = Path(ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_val = float("inf")
        bad_epochs = 0
        total_steps = self.cfg.epochs * len(train_loader)

        for epoch in range(self.cfg.epochs):
            self.model.train()
            running = 0.0
            n_seen = 0
            self.opt.zero_grad(set_to_none=True)

            for it, batch in enumerate(train_loader):
                lr = self._lr_at_step(self._step, total_steps)
                for g in self.opt.param_groups:
                    g["lr"] = lr

                batch = {k: v.to(self.cfg.device, non_blocking=True)
                         for k, v in batch.items() if torch.is_tensor(v)}

                with torch.autocast(device_type="mps",
                                    dtype=torch.bfloat16 if self.cfg.precision == "bf16" else torch.float32,
                                    enabled=self.cfg.precision != "fp32"):
                    pred = self.model(
                        batch["x"],
                        batch["station_xy"],
                        batch["station_elev"],
                        batch["station_value"],
                        batch["station_time"],
                        batch["station_mask"],
                    )
                    loss = masked_mse(pred, batch["target"], batch["target_mask"])
                    if self.physics_fn is not None:
                        w = self._physics_weight_at_epoch(epoch)
                        loss = loss + w * self.physics_fn(pred, batch)

                # accumulate
                (loss / self.cfg.grad_accum).backward()
                if (it + 1) % self.cfg.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.cfg.grad_clip)
                    self.opt.step()
                    self.opt.zero_grad(set_to_none=True)
                    self._step += 1

                running += loss.item() * batch["x"].size(0)
                n_seen += batch["x"].size(0)
                if it % self.cfg.log_every == 0:
                    log.info("ep=%d it=%d lr=%.2e loss=%.4f",
                             epoch, it, lr, loss.item())

            # ---- validation ----
            val_loss = self._evaluate(val_loader)
            log.info("ep=%d  train=%.4f  val=%.4f", epoch, running / max(1, n_seen), val_loss)

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                bad_epochs = 0
                torch.save(self.model.state_dict(), ckpt_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= self.cfg.early_stop_patience:
                    log.info("Early stopping at epoch %d", epoch)
                    break

        # restore best
        self.model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=self.cfg.device))
        return self.model

    # ------------------------------------------------------------
    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        tot = 0.0
        n = 0
        for batch in loader:
            batch = {k: v.to(self.cfg.device, non_blocking=True)
                     for k, v in batch.items() if torch.is_tensor(v)}
            pred = self.model(
                batch["x"],
                batch["station_xy"],
                batch["station_elev"],
                batch["station_value"],
                batch["station_time"],
                batch["station_mask"],
            )
            loss = masked_mse(pred, batch["target"], batch["target_mask"])
            tot += loss.item() * batch["x"].size(0)
            n += batch["x"].size(0)
        return tot / max(1, n)


# ---------------------------------------------------------------------
#  DiffusionTrainer — separate loop for the spatial EDM diffusion model
# ---------------------------------------------------------------------
#
#  This is the spatial diffusion model from src/models/diffusion.py
#  (not the CSDI time-series imputer, which has its own trainer in
#  src/imputation/training.py). The spatial diffusion model conditions
#  on the same input stack as the U-Net and produces samples on the
#  analysis grid for uncertainty quantification.
# ---------------------------------------------------------------------


class DiffusionTrainer:
    """Training loop for the spatial EDM diffusion model on MPS."""

    def __init__(self, cfg):
        from ..models.diffusion import DiffusionUNet, EDMConfig
        from ..utils.metal_utils import get_device

        self.cfg = cfg
        self.edm_cfg = EDMConfig(**cfg.models.diffusion.edm)
        self.net_cfg = dict(cfg.models.diffusion.network)
        dev_info = get_device(cfg.hardware.preferred_device)
        self.device = dev_info.device
        self.autocast_dtype = dev_info.autocast_dtype
        self.net = DiffusionUNet(**self.net_cfg).to(self.device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.models.diffusion.training.lr,
            weight_decay=cfg.models.diffusion.training.get("weight_decay", 1e-5),
        )
        self.grad_clip = cfg.models.diffusion.training.get("grad_clip", 1.0)
        self.n_epochs = cfg.models.diffusion.training.get("n_epochs", 60)
        self.batch_size = cfg.models.diffusion.training.get("batch_size", 4)
        self.ckpt = Path(cfg.paths.checkpoints) / "diffusion.pt"
        self.best_val = float("inf")
        self.global_step = 0

    @classmethod
    def from_config(cls, cfg) -> "DiffusionTrainer":
        return cls(cfg)

    # ------------------------------------------------------------------ #
    #  Data loader hook                                                  #
    # ------------------------------------------------------------------ #
    def _build_loaders(self):
        """Construct training and validation DataLoaders.

        The shipped implementation defers to the same TileDataset used by
        UNetTrainer; subclasses or callers may override this if the
        diffusion model wants a different sampling regime (e.g. wider
        crops or a different masked-observation rate).
        """
        # Resolved lazily so the trainer module doesn't drag in heavy
        # data dependencies at import time.
        from .trainer import TrainerConfig as _TC  # noqa: F401
        raise NotImplementedError(
            "DiffusionTrainer._build_loaders() is wired by the project's "
            "data-prep script (scripts/build_tiles.py) which produces a "
            "TileDataset shared with UNetTrainer. Call .fit(train_loader, "
            "val_loader) directly with pre-built loaders."
        )

    # ------------------------------------------------------------------ #
    #  Training                                                          #
    # ------------------------------------------------------------------ #
    def fit(self, train_loader=None, val_loader=None) -> Path:
        from ..models.diffusion import edm_loss
        from ..utils.metal_utils import (
            configure_metal_environment, empty_cache, report_memory,
        )
        configure_metal_environment()
        if train_loader is None:
            train_loader, val_loader = self._build_loaders()
        self.net.train()
        for epoch in range(self.n_epochs):
            for batch in train_loader:
                cond = batch["cond"].to(self.device)
                target = batch["target"].to(self.device)
                tokens = batch.get("station_tokens")
                mask = batch.get("station_mask")
                if tokens is not None:
                    tokens = tokens.to(self.device)
                    mask = mask.to(self.device)
                with torch.autocast(device_type=self.device.type,
                                    dtype=self.autocast_dtype):
                    loss = edm_loss(self.net, target, cond, tokens, mask,
                                    self.edm_cfg)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(),
                                               self.grad_clip)
                self.opt.step()
                self.global_step += 1
                if self.global_step % 50 == 0:
                    log.info("[diff] step=%d  loss=%.4f", self.global_step,
                             float(loss.item()))
            v = self._validate(val_loader) if val_loader is not None else float("nan")
            log.info("[diff] epoch=%d  val=%.4f (best=%.4f)", epoch, v, self.best_val)
            if v < self.best_val:
                self.best_val = v
                self.ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.net.state_dict(), self.ckpt)
                log.info("[diff] saved %s", self.ckpt)
            empty_cache(self.device)
            report_memory(tag=f"diff_epoch={epoch}", device=self.device)
        return self.ckpt

    @torch.no_grad()
    def _validate(self, val_loader) -> float:
        from ..models.diffusion import edm_loss
        self.net.eval()
        losses = []
        for batch in val_loader:
            cond = batch["cond"].to(self.device)
            target = batch["target"].to(self.device)
            tokens = batch.get("station_tokens")
            mask = batch.get("station_mask")
            if tokens is not None:
                tokens = tokens.to(self.device)
                mask = mask.to(self.device)
            l = edm_loss(self.net, target, cond, tokens, mask, self.edm_cfg)
            losses.append(float(l.item()))
        self.net.train()
        return float(np.mean(losses)) if losses else float("nan")
