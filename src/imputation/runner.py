"""
End-to-end gap-filling runner.

This module is the operational entry point. It:

1. Reads the QC'd station cache.
2. Detects and classifies gaps.
3. Routes each gap to its appropriate strategy.
4. Projects the result onto the physically feasible set.
5. Calibrates the per-cell uncertainty with the conformal adjustment.
6. Writes a *gap-filled cache* with three new columns per record:
   ``imp_flag``, ``imp_sigma``, ``imp_method``.

The output cache is the input to the spatial interpolation pipeline.
Imputed values are *not* removed downstream; instead they carry a
heteroskedastic weight equal to ``1 / (1 + (σ_imp / σ_obs)²)`` so that
the U-Net training loss naturally trusts real observations more.

The orchestrator is deliberately single-threaded along the time axis but
processes (station × variable) groups in parallel via a thread pool —
this avoids GIL contention for the NumPy/SciPy-heavy strategies while
keeping CSDI sampling on the MPS device serial.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch

from .conformal import ConformalCalibrator
from .csdi import CSDIConfig, CSDINet, csdi_sample_ensemble
from .gap_detection import (
    GAP_OBSERVED, GAP_TYPE_A, GAP_TYPE_B, GAP_TYPE_C, GAP_TYPE_D,
    GapDetectorConfig, classify_gaps, gap_summary,
)
from .projection import DEFAULT_BOUNDS, dykstra_project
from .strategies import (
    LocalLinearState, fill_medium_gaps, fill_sensor_specific, fill_short_gaps,
    register_analytical_regressors,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Runner                                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class ImputationRunner:
    """Top-level driver. Construct via :py:meth:`from_config`."""

    detector_cfg: GapDetectorConfig
    csdi_cfg: CSDIConfig
    csdi_net: Optional[CSDINet] = None
    calibrator: Optional[ConformalCalibrator] = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    n_workers: int = 8
    n_csdi_samples: int = 32
    n_csdi_steps: int = 40
    sigma_obs_per_var: Dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    #  Construction                                                      #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg) -> "ImputationRunner":
        from ..utils.metal_utils import get_device
        dev = get_device(cfg.hardware.preferred_device).device

        det_cfg = GapDetectorConfig(
            short_max_min=cfg.imputation.short_max_min,
            medium_max_min=cfg.imputation.medium_max_min,
        )
        csdi_cfg = CSDIConfig(**cfg.imputation.csdi)

        net = CSDINet(csdi_cfg).to(dev).eval()
        ckpt = Path(cfg.paths.checkpoints) / "csdi.pt"
        if ckpt.exists():
            net.load_state_dict(torch.load(ckpt, map_location=dev))
        else:
            logger.warning("No CSDI checkpoint at %s — Type C gaps will be skipped.", ckpt)
            net = None

        cal_path = Path(cfg.paths.checkpoints) / "conformal.json"
        calibrator = ConformalCalibrator.load(cal_path) if cal_path.exists() else None

        return cls(
            detector_cfg=det_cfg,
            csdi_cfg=csdi_cfg,
            csdi_net=net,
            calibrator=calibrator,
            device=dev,
            n_workers=cfg.imputation.n_workers,
            n_csdi_samples=cfg.imputation.n_csdi_samples,
            n_csdi_steps=cfg.imputation.n_csdi_steps,
            sigma_obs_per_var=dict(cfg.imputation.sigma_obs),
        )

    # ------------------------------------------------------------------ #
    #  Per-station-variable strategy dispatch                            #
    # ------------------------------------------------------------------ #
    def _fill_a_b_d(
        self,
        variable: str,
        times: np.ndarray,
        values: np.ndarray,
        is_valid: np.ndarray,
        gap_type: np.ndarray,
        sibling_values: Dict[str, np.ndarray],
        sibling_valid: Dict[str, np.ndarray],
        neigh_mean: Optional[np.ndarray],
        cv_regressors: Dict,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the cheap strategies (A, B, D) for one station-variable series."""
        filled = values.astype(np.float32).copy()
        sigma = np.zeros_like(filled)
        method = gap_type.astype(np.uint8).copy()

        # Type A.
        f_a, s_a = fill_short_gaps(times, values, is_valid, gap_type)
        mask_a = gap_type == GAP_TYPE_A
        filled[mask_a] = f_a[mask_a]
        sigma[mask_a] = s_a[mask_a]

        # Type B.
        f_b, s_b = fill_medium_gaps(times, values, is_valid, gap_type,
                                    neigh_mean=neigh_mean)
        mask_b = gap_type == GAP_TYPE_B
        filled[mask_b] = f_b[mask_b]
        sigma[mask_b] = s_b[mask_b]

        # Type D. Variables without an analytical regressor get a
        # fitted per-station ridge (see src/imputation/ridge_fill.py).
        if cv_regressors is not None and variable not in cv_regressors \
                and variable != "precip" \
                and (gap_type == GAP_TYPE_D).any():
            from .ridge_fill import fit_station_ridge
            _rr = fit_station_ridge(variable, times, values, is_valid,
                                    sibling_values, sibling_valid)
            if _rr is not None:
                cv_regressors = dict(cv_regressors)
                cv_regressors[variable] = _rr
        if cv_regressors:
            f_d, s_d = fill_sensor_specific(
                variable, sibling_values, sibling_valid, gap_type, cv_regressors,
            )
            mask_d = gap_type == GAP_TYPE_D
            filled[mask_d] = f_d[mask_d]
            sigma[mask_d] = s_d[mask_d]

        return filled, sigma, method

    # ------------------------------------------------------------------ #
    #  CSDI batch driver for Type C                                      #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def _fill_type_c_batch(
        self,
        window_obs: np.ndarray,           # (B, V, T)
        window_mask: np.ndarray,          # (B, V, T) 1 = observed
        target_mask: np.ndarray,          # (B, V, T) 1 = Type C gap to fill
        side: np.ndarray,                 # (B, C, T)
        neigh_vals: np.ndarray,           # (B, V, T, K)
        neigh_mask: np.ndarray,           # (B, V, T, K)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run CSDI on a batch of windows. Returns (mean, std) over draws."""
        if self.csdi_net is None:
            return np.full_like(window_obs, np.nan, dtype=np.float32), \
                   np.full_like(window_obs, np.inf, dtype=np.float32)

        d = self.device
        x = torch.from_numpy(window_obs).to(d, torch.float32)
        cm = torch.from_numpy(window_mask).to(d, torch.float32)
        tm = torch.from_numpy(target_mask).to(d, torch.float32)
        sd = torch.from_numpy(side).to(d, torch.float32)
        nv = torch.from_numpy(neigh_vals).to(d, torch.float32)
        nm = torch.from_numpy(neigh_mask).to(d, torch.float32)

        draws = csdi_sample_ensemble(
            self.csdi_net, x, cm, tm, sd, nv, nm,
            self.csdi_cfg, n_samples=self.n_csdi_samples, n_steps=self.n_csdi_steps,
        )                                              # (K, B, V, T)

        mean = draws.mean(0).cpu().numpy().astype(np.float32)
        std = draws.std(0).cpu().numpy().astype(np.float32)
        return mean, std

    # ------------------------------------------------------------------ #
    #  Driver                                                            #
    # ------------------------------------------------------------------ #
    def run(
        self,
        in_cache: Path,
        out_cache: Path,
        covariate_lookup,                # callable: time -> ndarray (C, T)
        neighbor_index,                  # callable: station, time -> (K-nearest values, mask)
    ) -> Path:
        """Fill all gaps in ``in_cache`` and write to ``out_cache``.

        Parameters
        ----------
        in_cache
            QC'd station Parquet from :class:`MesonetLoader`.
        out_cache
            Output Parquet path.
        covariate_lookup, neighbor_index
            Functors injected from the main pipeline. Kept abstract here
            so the runner is testable without the satellite stack.
        """
        df = pl.read_parquet(in_cache)
        logger.info("Loaded %d observations from %s", len(df), in_cache)

        df = classify_gaps(df, cfg=self.detector_cfg,
                           cadence_minutes=getattr(self, 'cadence_minutes', 60))
        logger.info("Gap classification summary:\n%s", gap_summary(df))

        # New columns to populate.
        n = len(df)
        imp_flag = df["gap_type"].to_numpy().astype(np.uint8)
        imp_sigma = np.zeros(n, dtype=np.float32)
        imp_value = df["value"].to_numpy().astype(np.float32).copy()

        cv_regs = register_analytical_regressors()

        # ---------- Cheap strategies in a thread pool ---------- #
        def _one_group(group):
            station_id, variable = group[0]["station_id"][0], group[0]["variable"][0]
            grp_df = group[0].sort("time")
            idx = grp_df["__row_index"].to_numpy()
            times = grp_df["time"].to_numpy()
            values = grp_df["value"].to_numpy().astype(np.float32)
            valid = grp_df["is_valid"].to_numpy()
            gtype = grp_df["gap_type"].to_numpy().astype(np.uint8)

            # Sibling variables at the same station: minimal join.
            sibling = group[1]
            sib_v = {v: sibling[v]["value"] for v in sibling}
            sib_m = {v: sibling[v]["is_valid"] for v in sibling}

            neigh_mean = neighbor_index.mean_series(station_id, variable, times)

            f, s, _ = self._fill_a_b_d(
                variable, times, values, valid, gtype,
                sib_v, sib_m, neigh_mean, cv_regs,
            )
            return idx, f, s

        df_indexed = df.with_row_index("__row_index")
        groups = _prepare_groups(df_indexed)

        with ThreadPoolExecutor(max_workers=self.n_workers) as ex:
            for idx, f_arr, s_arr in ex.map(_one_group, groups):
                imp_value[idx] = f_arr
                imp_sigma[idx] = s_arr

        # ---------- CSDI for Type C in batched windows ---------- #
        if (df["gap_type"] == GAP_TYPE_C).any() and self.csdi_net is not None:
            logger.info("Running CSDI on Type C gaps...")
            self._impute_long_gaps(
                df_indexed, imp_value, imp_sigma,
                covariate_lookup, neighbor_index,
            )

        # ---------- Conformal calibration ---------- #
        if self.calibrator is not None:
            # Apply ONLY to diffusion (type C) fills: the adjustment was
            # fitted on the diffusion ensemble, and observed rows enter
            # with sigma=0 (an additive Q-hat would turn that into
            # nonsense). Floor at 0: Q-hat was fitted on quantile
            # intervals but is applied to +/-sigma bands, so narrowing
            # can exceed the raw sigma (see PARTB notes).
            is_c = imp_flag == GAP_TYPE_C
            for var in df["variable"].unique().to_list():
                m = (df["variable"].to_numpy() == var) & is_c
                if not m.any():
                    continue
                lo = imp_value[m] - imp_sigma[m]
                hi = imp_value[m] + imp_sigma[m]
                lo_c, hi_c = self.calibrator.apply(var, lo, hi)
                imp_sigma[m] = np.maximum(0.5 * (hi_c - lo_c), 0.0)

        # ---------- Physical projection (per timestamp, all vars) ---------- #
        imp_value, imp_sigma = self._project_all(df, imp_value, imp_sigma)

        # ---------- Write output ---------- #
        out = (
            df.with_columns(
                pl.Series("value_filled", imp_value),
                pl.Series("imp_sigma", imp_sigma),
                pl.Series("imp_flag", imp_flag),
            )
        )
        out_cache.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(out_cache)
        logger.info("Wrote gap-filled cache to %s", out_cache)
        return out_cache

    # ------------------------------------------------------------------ #
    #  Internal: CSDI batching                                           #
    # ------------------------------------------------------------------ #
    def _impute_long_gaps(
        self,
        df: pl.DataFrame,
        imp_value: np.ndarray,
        imp_sigma: np.ndarray,
        covariate_lookup,
        neighbor_index,
    ) -> None:
        """Build sliding windows around each Type C run and run CSDI."""
        T = self.csdi_cfg.seq_len
        # Identify run ids that are Type C.
        runs = (
            df.filter(pl.col("gap_type") == GAP_TYPE_C)
            .group_by(["station_id", "variable", "run_id"])
            .agg(
                pl.col("time").min().alias("t_start"),
                pl.col("time").max().alias("t_end"),
            )
        )
        # Global-row lookup for type-C rows: window_for cannot know cache
        # row indices (it re-reads the parquet, which has none), so we
        # scatter by (station, variable, time) instead.
        import pandas as _pd
        _csub = df.with_row_index("__gi").filter(
            pl.col("gap_type") == GAP_TYPE_C)
        _lut = {(sid, var, _pd.Timestamp(t)): int(gi)
                for sid, var, t, gi in zip(
                    _csub["station_id"].to_list(),
                    _csub["variable"].to_list(),
                    _csub["time"].to_list(),
                    _csub["__gi"].to_list())}
        logger.info("type-C scatter LUT: %d rows", len(_lut))

        cad = getattr(self, "cadence_minutes", 60)
        step = _pd.Timedelta(minutes=cad)
        tile_span = _pd.Timedelta(minutes=T * cad)
        jobs = []
        for row in runs.iter_rows(named=True):
            t0 = _pd.Timestamp(row["t_start"])
            t1 = _pd.Timestamp(row["t_end"])
            seg = t0
            while seg <= t1:
                seg_end = min(seg + tile_span - step, t1)
                jobs.append((row, seg, seg_end))
                seg = seg_end + step
        # Per-(station, variable) sorted row times, for tile skipping.
        _times_by = {}
        for (sid, var, t) in _lut:
            _times_by.setdefault((sid, var), []).append(t.value)
        _times_by = {k: np.sort(np.array(v, dtype=np.int64))
                     for k, v in _times_by.items()}
        jobs = [(row, s0, s1) for (row, s0, s1) in jobs
                if (lambda arr: arr is not None and
                    np.searchsorted(arr, s1.value, side="right")
                    > np.searchsorted(arr, s0.value, side="left"))
                   (_times_by.get((row["station_id"], row["variable"])))]
        logger.info("type-C tiling: %d runs -> %d windows", len(runs),
                    len(jobs))
        for row, seg_start, seg_end in jobs:
            window = neighbor_index.window_for(
                station_id=row["station_id"],
                t_start=seg_start,
                t_end=seg_end,
                seq_len=T,
            )
            if window is None:
                logger.warning("type-C window skipped (no neighbor data): "
                               "%s %s %s..%s", row["station_id"],
                               row["variable"], row["t_start"], row["t_end"])
                continue

            # Normalize the window with the TRAINING stats (set by the fill
            # driver as self.norm_stats); the model expects standardized
            # inputs. Aligned by variable NAME to survive missing channels.
            norm = getattr(self, "norm_stats", None)
            if norm is not None:
                mu_all, sd_all, name_order = norm
                wvars = window.get("variables")
                if wvars is None:
                    raise RuntimeError(
                        "window lacks 'variables' -- feature_engineering "
                        "patch not applied")
                vidx = [name_order.index(v) for v in wvars]
                mu = mu_all[vidx][:, None]
                sd = sd_all[vidx][:, None]
                window = dict(window)
                window["values"] = ((window["values"] - mu) / sd
                                    * window["mask"])
                window["neigh_vals"] = ((window["neigh_vals"] - mu[..., None])
                                        / sd[..., None]
                                        * window["neigh_mask"])
            mean, std = self._fill_type_c_batch(
                window_obs=window["values"][None],
                window_mask=window["mask"][None],
                target_mask=window["target"][None],
                side=covariate_lookup(row["station_id"], window["times"])[None],
                neigh_vals=window["neigh_vals"][None],
                neigh_mask=window["neigh_mask"][None],
            )

            if norm is not None:
                # Back to physical units: mean (1,V,T), sd/mu (V,1).
                mean = mean * sd[None] + mu[None]
                std = std * sd[None]
            # Scatter back into the global arrays.
            fin = float(np.isfinite(mean).mean())
            if fin < 1.0:
                logger.warning("type-C diffusion output %.1f%% finite for "
                               "%s/%s -- inputs likely contained NaN",
                               100 * fin, row["station_id"], row["variable"])
            wvars = window.get("variables")
            if wvars is None or row["variable"] not in wvars:
                logger.warning("run variable %s absent from window; skipped",
                               row["variable"])
                continue
            vi0 = wvars.index(row["variable"])
            wt = _pd.DatetimeIndex(_pd.to_datetime(window["times"]))
            wt = (wt.tz_localize("UTC") if wt.tz is None
                  else wt.tz_convert("UTC"))
            n_hit = 0
            for ti0, t in enumerate(wt):
                if t < seg_start or t > seg_end:
                    continue          # this row belongs to another tile
                gi = _lut.get((row["station_id"], row["variable"], t))
                if gi is None:
                    continue
                imp_value[gi] = mean[0][vi0, ti0]
                imp_sigma[gi] = std[0][vi0, ti0]
                n_hit += 1
            logger.info("type-C fill %s/%s: %d rows written",
                        row["station_id"], row["variable"], n_hit)

    # ------------------------------------------------------------------ #
    #  Per-timestamp projection                                          #
    # ------------------------------------------------------------------ #
    def _project_all(
        self,
        df: pl.DataFrame,
        values: np.ndarray,
        sigma: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply Dykstra projection to each station-timestamp row."""
        wide = (
            df.with_columns(pl.Series("value_filled", values))
            .pivot(values="value_filled", index=["station_id", "time"], on="variable")
        )
        var_cols = [c for c in wide.columns if c not in ("station_id", "time")]
        arrs = {v: wide[v].to_numpy().astype(np.float64) for v in var_cols}

        projected = dykstra_project(arrs)

        # Map back into long format. Build (station_id, time) → projected dict.
        long_idx = df.select(["station_id", "time", "variable"]).with_row_index("__i")
        wide_idx = wide.select(["station_id", "time"]).with_row_index("__j")
        joined = long_idx.join(wide_idx, on=["station_id", "time"], how="left")
        i = joined["__i"].to_numpy()
        j = joined["__j"].to_numpy()
        vars_ = joined["variable"].to_numpy()

        out_values = values.copy()
        for v in var_cols:
            sel = vars_ == v
            out_values[i[sel]] = projected[v][j[sel]].astype(np.float32)
        return out_values, sigma


# --------------------------------------------------------------------------- #
#  Helpers                                                                    #
# --------------------------------------------------------------------------- #
def _prepare_groups(df: pl.DataFrame):
    """Yield ((station_id, variable) group, sibling dict) pairs."""
    by_station = df.partition_by("station_id", maintain_order=True)
    for station_df in by_station:
        sibling = {}
        for v_name, v_df in station_df.group_by("variable", maintain_order=True):
            sibling[v_name[0]] = {
                "value": v_df["value"].to_numpy().astype(np.float32),
                "is_valid": v_df["is_valid"].to_numpy(),
            }
        for v_name, v_df in station_df.group_by("variable", maintain_order=True):
            yield ((v_df, sibling))
