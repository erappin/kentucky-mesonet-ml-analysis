"""
CSDI training loop.

Separate from ``src/training/trainer.py`` (which handles the main spatial
U-Net and the spatial diffusion model) because the imputer:

* Operates on station time-series rather than 2-D fields.
* Uses a different sampling distribution (synthetic-mask augmentation).
* Has its own conformal-calibration phase after training.

The training data are windows of length ``T`` (typically 288 = 24 h at
5-min cadence) extracted from the validation-passed station cache. Each
window carries:

* ``x``     — multivariate observation values (z-scored per variable).
* ``mask``  — 1 where the value is a real observation.
* ``side``  — co-located covariate stack interpolated to the window's
              timestamps.
* ``neigh`` — values + masks of the K nearest *valid* stations.

Synthetic gaps are added on the fly by :func:`synthetic_mask` from
``csdi.py``. The empirical gap-length distribution is built once from the
real outages in the training cache so the model trains on realistic
missingness patterns.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..utils.metal_utils import (
    configure_metal_environment, empty_cache, get_device, report_memory,
)
from .conformal import ConformalCalibrator
from .csdi import CSDIConfig, CSDINet, csdi_edm_loss, csdi_sample_ensemble, synthetic_mask

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Dataset                                                                    #
# --------------------------------------------------------------------------- #
class CSDIWindowDataset(Dataset):
    """Sliding-window dataset over the multi-station cache.

    The cache is held in memory as a few NumPy arrays of shape
    ``(n_stations, n_vars, n_times)`` for values and masks, plus a
    parallel ``(n_stations, n_side, n_times)`` covariate tensor and a
    ``(n_stations, n_neighbors)`` neighbour-id table.
    """

    def __init__(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        side: np.ndarray,
        neighbor_ids: np.ndarray,
        seq_len: int,
        stride: int,
    ):
        self.values = values
        self.mask = mask
        self.side = side
        self.neighbor_ids = neighbor_ids
        self.seq_len = seq_len
        self.stride = stride
        self.n_stations, self.n_vars, self.n_times = values.shape
        self.windows_per_station = max(1, (self.n_times - seq_len) // stride + 1)

    def __len__(self) -> int:
        return self.n_stations * self.windows_per_station

    def __getitem__(self, idx: int):
        s = idx // self.windows_per_station
        w = idx % self.windows_per_station
        t0 = w * self.stride
        t1 = t0 + self.seq_len

        x = self.values[s, :, t0:t1]                       # (V, T)
        m = self.mask[s, :, t0:t1].astype(np.float32)
        side = self.side[s, :, t0:t1]                      # (C, T)

        # Gather neighbour values/masks: (V, T, K).
        neigh = self.neighbor_ids[s]                       # (K,)
        nv = self.values[neigh][:, :, t0:t1]               # (K, V, T)
        nm = self.mask[neigh][:, :, t0:t1].astype(np.float32)
        nv = nv.transpose(1, 2, 0)                          # (V, T, K)
        nm = nm.transpose(1, 2, 0)                          # (V, T, K)

        return {
            "x": torch.from_numpy(x).float(),
            "mask": torch.from_numpy(m),
            "side": torch.from_numpy(side).float(),
            "neigh_vals": torch.from_numpy(nv).float(),
            "neigh_mask": torch.from_numpy(nm),
        }


# --------------------------------------------------------------------------- #
#  Trainer                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class CSDITrainerConfig:
    csdi: CSDIConfig
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 8
    n_epochs: int = 80
    warmup_steps: int = 1000
    grad_clip: float = 1.0
    log_every: int = 50
    val_every: int = 1
    p_block: float = 0.5
    p_random: float = 0.25
    p_var_dropout: float = 0.05


class CSDITrainer:
    """Single-GPU (MPS) training loop with AdamW + cosine schedule."""

    def __init__(
        self,
        cfg: CSDITrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        block_len_dist: np.ndarray,
        ckpt_dir: Path,
    ):
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.block_len_dist = block_len_dist
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        dev_info = get_device("cuda")
        self.device = dev_info.device
        self.autocast_dtype = dev_info.autocast_dtype

        self.net = CSDINet(cfg.csdi).to(self.device)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
        self.rng = np.random.default_rng(20260101)
        self.global_step = 0
        self.best_val = float("inf")

    # ------------------------------------------------------------------ #
    #  LR schedule                                                       #
    # ------------------------------------------------------------------ #
    def _lr_at(self, step: int, total: int) -> float:
        if step < self.cfg.warmup_steps:
            return self.cfg.lr * step / self.cfg.warmup_steps
        progress = (step - self.cfg.warmup_steps) / max(1, total - self.cfg.warmup_steps)
        return self.cfg.lr * 0.5 * (1 + np.cos(np.pi * progress))

    # ------------------------------------------------------------------ #
    #  Train / val steps                                                 #
    # ------------------------------------------------------------------ #
    def _augment_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Generate synthetic gaps for the batch."""
        return synthetic_mask(
            mask, self.rng, self.block_len_dist,
            p_var_dropout=self.cfg.p_var_dropout,
            p_block=self.cfg.p_block,
            p_random=self.cfg.p_random,
        )

    def train_step(self, batch) -> float:
        x = batch["x"].to(self.device)
        mask = batch["mask"].to(self.device)
        side = batch["side"].to(self.device)
        nv = batch["neigh_vals"].to(self.device)
        nm = batch["neigh_mask"].to(self.device)
        target_mask = self._augment_mask(mask)

        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            loss = csdi_edm_loss(
                self.net, x, mask, target_mask, side, nv, nm, self.cfg.csdi,
            )
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def val_loss(self) -> float:
        self.net.eval()
        losses = []
        for batch in self.val_loader:
            x = batch["x"].to(self.device)
            mask = batch["mask"].to(self.device)
            side = batch["side"].to(self.device)
            nv = batch["neigh_vals"].to(self.device)
            nm = batch["neigh_mask"].to(self.device)
            target_mask = self._augment_mask(mask)
            loss = csdi_edm_loss(self.net, x, mask, target_mask, side, nv, nm, self.cfg.csdi)
            losses.append(float(loss.item()))
        self.net.train()
        return float(np.mean(losses)) if losses else float("nan")

    # ------------------------------------------------------------------ #
    #  Driver                                                            #
    # ------------------------------------------------------------------ #
    def fit(self) -> Path:
        configure_metal_environment()
        total_steps = self.cfg.n_epochs * len(self.train_loader)
        self.net.train()

        for epoch in range(self.cfg.n_epochs):
            for batch in self.train_loader:
                lr = self._lr_at(self.global_step, total_steps)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                loss = self.train_step(batch)
                self.global_step += 1
                if self.global_step % self.cfg.log_every == 0:
                    logger.info("step=%6d  lr=%.2e  loss=%.4f", self.global_step, lr, loss)

            if (epoch + 1) % self.cfg.val_every == 0:
                v = self.val_loss()
                logger.info("epoch=%3d  val_loss=%.4f  (best=%.4f)", epoch, v, self.best_val)
                if v < self.best_val:
                    self.best_val = v
                    ckpt = self.ckpt_dir / "csdi.pt"
                    torch.save(self.net.state_dict(), ckpt)
                    logger.info("Saved %s", ckpt)
                empty_cache(self.device)
                report_memory(tag=f"epoch={epoch}", device=self.device)

        return self.ckpt_dir / "csdi.pt"


# --------------------------------------------------------------------------- #
#  Conformal calibration phase                                                #
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def calibrate(
    net: CSDINet,
    val_loader: DataLoader,
    cfg: CSDIConfig,
    block_len_dist: np.ndarray,
    alpha: float = 0.10,
    n_samples: int = 32,
    device: Optional[torch.device] = None,
) -> ConformalCalibrator:
    """Fit a :class:`ConformalCalibrator` on the validation year.

    For each batch, apply a synthetic mask, sample an ensemble, take the
    α/2 and 1−α/2 quantiles as the lower/upper bounds, and accumulate
    (y_true, q_lo, q_hi) tuples per variable.
    """
    device = device or get_device("mps").device
    net.eval()
    rng = np.random.default_rng(42)
    cal = ConformalCalibrator(alpha=alpha, n_strata=1)

    pooled: dict[int, dict[str, list]] = {}
    for batch in val_loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        side = batch["side"].to(device)
        nv = batch["neigh_vals"].to(device)
        nm = batch["neigh_mask"].to(device)

        target = synthetic_mask(mask, rng, block_len_dist,
                                p_block=0.7, p_random=0.0, p_var_dropout=0.1)
        cond = mask * (1.0 - target)
        x_obs = x * cond
        draws = csdi_sample_ensemble(
            net, x_obs, cond, target, side, nv, nm, cfg,
            n_samples=n_samples, n_steps=40,
        )                                              # (K, B, V, T)
        q_lo = torch.quantile(draws, alpha / 2, dim=0)
        q_hi = torch.quantile(draws, 1 - alpha / 2, dim=0)

        # Bucket per variable.
        for v in range(cfg.n_vars):
            sel = target[:, v, :].bool().cpu().numpy()
            if not sel.any():
                continue
            pooled.setdefault(v, {"y": [], "lo": [], "hi": []})
            pooled[v]["y"].append(x[:, v, :].cpu().numpy()[sel])
            pooled[v]["lo"].append(q_lo[:, v, :].cpu().numpy()[sel])
            pooled[v]["hi"].append(q_hi[:, v, :].cpu().numpy()[sel])

    for v, buckets in pooled.items():
        y = np.concatenate(buckets["y"])
        lo = np.concatenate(buckets["lo"])
        hi = np.concatenate(buckets["hi"])
        cal.fit_variable(str(v), y, lo, hi)
        cov = cal.empirical_coverage(str(v), y, lo, hi)
        logger.info("var=%d  n=%d  Q̂=%.4f  empirical_coverage=%.3f",
                    v, len(y), float(cal.adjustments[str(v)][0]), cov)
    return cal
