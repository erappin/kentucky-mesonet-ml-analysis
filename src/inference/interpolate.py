"""
End-to-end inference: load models -> build features -> run all level-0 models
-> stack -> write Zarr.

This module is the *only* place that knows how to compose the trained pieces
into a working analysis. Training and evaluation are kept separate.

Typical entry point::

    runner = InferenceRunner.from_config(cfg)
    runner.run(start="2025-01-01", end="2025-01-31")

Outputs are written to ``cfg.paths.output_zarr`` with one variable per data
variable plus a ``*_uncertainty`` field derived from the diffusion ensemble.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import xarray as xr
import zarr
from omegaconf import DictConfig, OmegaConf

from ..data.mesonet_loader import MesonetLoader
from ..data.satellite_loader import CovariateStack
from ..features.feature_engineering import build_feature_block
from ..models.attention_unet import AttentionUNet, physical_output_head
from ..models.diffusion import DiffusionUNet, EDMConfig, sample_ensemble
from ..models.ensemble import RidgeStacker, diffusion_uncertainty, stacked_field
from ..models.gradient_boosting import GradientBoostingModels
from ..utils.grid import GridSpec, build_time_index
from ..utils.metal_utils import (
    configure_metal_environment,
    empty_cache,
    get_device,
    mlx_available,
    report_memory,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Runner                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class InferenceRunner:
    cfg: DictConfig
    grid: GridSpec
    mesonet: MesonetLoader
    covariates: CovariateStack
    gbm: GradientBoostingModels
    unet: AttentionUNet
    diffusion: DiffusionUNet
    diffusion_cfg: EDMConfig
    stacker: RidgeStacker
    device: torch.device

    # ------------------------------------------------------------------ #
    #  Construction                                                      #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: DictConfig) -> "InferenceRunner":
        """Load all components from disk according to ``cfg``."""
        configure_metal_environment(
            high_watermark_ratio=cfg.hardware.mps_high_watermark,
            omp_threads=cfg.hardware.omp_threads,
        )
        dev_info = get_device(cfg.hardware.preferred_device)
        device = dev_info.device
        logger.info("Inference device: %s", device)

        grid = GridSpec(
            lon_min=cfg.grid.lon_min,
            lon_max=cfg.grid.lon_max,
            lat_min=cfg.grid.lat_min,
            lat_max=cfg.grid.lat_max,
            dx=cfg.grid.dx_m,
            dt_minutes=cfg.grid.dt_minutes,
        )

        mesonet = MesonetLoader(
            data_dir=Path(cfg.paths.mesonet_csv_dir),
            qc_cfg=cfg.qc,
        )
        covariates = CovariateStack.from_config(cfg)

        gbm = GradientBoostingModels.load(Path(cfg.paths.checkpoints) / "gbm")

        unet = AttentionUNet(**cfg.models.unet).to(device).eval()
        unet.load_state_dict(
            torch.load(Path(cfg.paths.checkpoints) / "unet.pt", map_location=device)
        )

        diffusion_cfg = EDMConfig(**cfg.models.diffusion.edm)
        diffusion = DiffusionUNet(**cfg.models.diffusion.network).to(device).eval()
        diffusion.load_state_dict(
            torch.load(Path(cfg.paths.checkpoints) / "diffusion.pt", map_location=device)
        )

        stacker = RidgeStacker.load(Path(cfg.paths.checkpoints) / "stacker.joblib")

        return cls(
            cfg=cfg,
            grid=grid,
            mesonet=mesonet,
            covariates=covariates,
            gbm=gbm,
            unet=unet,
            diffusion=diffusion,
            diffusion_cfg=diffusion_cfg,
            stacker=stacker,
            device=device,
        )

    # ------------------------------------------------------------------ #
    #  Per-timestep prediction                                           #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def predict_one(self, t: np.datetime64) -> Dict[str, np.ndarray]:
        """Produce a single (ny, nx) prediction for each variable at time ``t``.

        Returns
        -------
        dict
            ``{var: ndarray}`` plus ``{f"{var}_uncertainty": ndarray}`` for
            variables in ``cfg.variables_with_uncertainty``.
        """
        # 1) Pull station observations valid at t (with QC + availability mask).
        stations = self.mesonet.snapshot(t)
        if stations.empty:
            logger.warning("No valid station observations at %s; skipping.", t)
            return {}

        # 2) Build the per-cell feature block (k-NN, IDW prior, covariates,
        #    time encodings, solar geometry).
        features = build_feature_block(
            t=t,
            stations=stations,
            grid=self.grid,
            covariates=self.covariates.at_time(t),
            k=self.cfg.features.k_neighbors,
        )

        ny, nx = self.grid.shape
        out: Dict[str, np.ndarray] = {}

        for var in self.cfg.variables:
            name = var.name

            # ---------- Level-0 (a): LightGBM tabular ---------- #
            gbm_pred = self.gbm.predict(name, features["tabular"]).reshape(ny, nx)

            # ---------- Level-0 (b): Attention U-Net ----------- #
            unet_in = features["spatial"][None]                # (1, C, ny, nx)
            station_tokens = features["station_tokens"][None]   # (1, S, D)
            station_mask = features["station_mask"][None]       # (1, S)
            unet_t = torch.from_numpy(unet_in).to(self.device, dtype=torch.float32)
            tok_t = torch.from_numpy(station_tokens).to(self.device, dtype=torch.float32)
            msk_t = torch.from_numpy(station_mask).to(self.device, dtype=torch.bool)

            raw = self.unet(unet_t, tok_t, msk_t)[:, var.unet_channel]
            unet_pred = physical_output_head(raw, var.name).squeeze(0).cpu().numpy()

            # ---------- Level-0 (c): Diffusion ensemble -------- #
            if var.use_diffusion:
                ens = sample_ensemble(
                    self.diffusion,
                    cond=unet_t,                # condition on covariate stack
                    station_tokens=tok_t,
                    station_mask=msk_t,
                    cfg=self.diffusion_cfg,
                    n_samples=self.cfg.models.diffusion.n_ensemble,
                    var_channel=var.diff_channel,
                    device=self.device,
                )  # (n_samples, ny, nx) numpy
                diff_mean = ens.mean(axis=0)
                diff_unc = diffusion_uncertainty(ens)   # dict of summary stats
            else:
                diff_mean = unet_pred
                diff_unc = None

            # ---------- Level-1: Ridge stacking ---------------- #
            stacked = stacked_field(
                stacker=self.stacker,
                var=name,
                gbm=gbm_pred,
                unet=unet_pred,
                diffusion=diff_mean,
                context=features["context_per_cell"],
            )
            out[name] = stacked.astype(np.float32)
            if diff_unc is not None:
                out[f"{name}_std"] = diff_unc["std"].astype(np.float32)
                out[f"{name}_p10"] = diff_unc["p10"].astype(np.float32)
                out[f"{name}_p90"] = diff_unc["p90"].astype(np.float32)

        return out

    # ------------------------------------------------------------------ #
    #  Driver loop                                                       #
    # ------------------------------------------------------------------ #
    def run(self, start: str, end: str) -> Path:
        """Produce analyses for every timestep in [start, end] (inclusive).

        Writes a single Zarr store at ``cfg.paths.output_zarr``. The store
        is appended-to along the time dimension, so re-running on an
        overlapping period is idempotent (existing timesteps are overwritten).
        """
        times = build_time_index(start, end, self.grid.dt_minutes)
        out_path = Path(self.cfg.paths.output_zarr)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Build a template dataset describing the schema (no data yet).
        var_dtypes = {v.name: np.float32 for v in self.cfg.variables}
        for v in self.cfg.variables:
            if v.use_diffusion:
                var_dtypes[f"{v.name}_std"] = np.float32
                var_dtypes[f"{v.name}_p10"] = np.float32
                var_dtypes[f"{v.name}_p90"] = np.float32
        template = self.grid.empty_dataset(var_dtypes)

        if not out_path.exists():
            template.to_zarr(
                out_path,
                mode="w",
                encoding={
                    v: {"chunks": (24, 512, 512), "compressor": zarr.Blosc(cname="zstd", clevel=3)}
                    for v in var_dtypes
                },
            )
            logger.info("Initialized empty Zarr store at %s", out_path)

        # Iterate timesteps.
        for i, t in enumerate(times):
            pred = self.predict_one(t)
            if not pred:
                continue

            # Wrap into an xarray Dataset with a single time element.
            step_ds = xr.Dataset(
                {k: (("time", "y", "x"), v[None]) for k, v in pred.items()},
                coords={
                    "time": ("time", np.array([t], dtype="datetime64[ns]")),
                    "y": template["y"],
                    "x": template["x"],
                    "lon": template["lon"],
                    "lat": template["lat"],
                },
            )
            step_ds.to_zarr(out_path, append_dim="time")

            if (i + 1) % 24 == 0:
                logger.info("Wrote %d / %d analyses (%s)", i + 1, len(times), t)
                report_memory(tag=str(t), device=self.device)
                empty_cache(self.device)

        return out_path


# --------------------------------------------------------------------------- #
#  CLI helper (also used by scripts/run_pipeline.py)                          #
# --------------------------------------------------------------------------- #
def run_inference(config_path: str, start: str, end: str) -> Path:
    cfg = OmegaConf.load(config_path)
    runner = InferenceRunner.from_config(cfg)
    return runner.run(start, end)
