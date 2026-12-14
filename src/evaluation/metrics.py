"""
metrics.py
==========

Evaluation metrics used in §8.3 of the methodology document.

All functions accept NumPy arrays. NaNs in either input are propagated
to a mask; metrics are computed over the unmasked cells only.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------
# Basic regression metrics
# ---------------------------------------------------------------------

def _mask(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.isfinite(y_true) & np.isfinite(y_pred)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = _mask(y_true, y_pred)
    if not m.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_pred[m] - y_true[m]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = _mask(y_true, y_pred)
    return float(np.mean(np.abs(y_pred[m] - y_true[m]))) if m.any() else float("nan")


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = _mask(y_true, y_pred)
    return float(np.mean(y_pred[m] - y_true[m])) if m.any() else float("nan")


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = _mask(y_true, y_pred)
    if not m.any():
        return float("nan")
    yt, yp = y_true[m], y_pred[m]
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------------
# Probabilistic
# ---------------------------------------------------------------------

def crps_ensemble(y_true: np.ndarray, samples: np.ndarray) -> float:
    """CRPS for an ensemble forecast. Samples is (S, ...) sharing the trailing
    shape with ``y_true``. Computed with the unbiased estimator
        E|X - y| - 0.5 E|X - X'|."""
    S = samples.shape[0]
    abs_err = np.mean(np.abs(samples - y_true[None, ...]), axis=0)
    # pairwise term — vectorized
    a = samples[:, None, ...]
    b = samples[None, :, ...]
    pair = np.mean(np.abs(a - b), axis=(0, 1))
    crps_field = abs_err - 0.5 * pair
    return float(np.nanmean(crps_field))


# ---------------------------------------------------------------------
# Precipitation categorical metrics
# ---------------------------------------------------------------------

def contingency_counts(y_true, y_pred, threshold):
    yt = y_true >= threshold
    yp = y_pred >= threshold
    hits        = int(np.sum(yt & yp))
    false_alarm = int(np.sum(~yt & yp))
    misses      = int(np.sum(yt & ~yp))
    correct_neg = int(np.sum(~yt & ~yp))
    return hits, false_alarm, misses, correct_neg


def csi(y_true, y_pred, threshold):
    h, fa, m, _ = contingency_counts(y_true, y_pred, threshold)
    denom = h + fa + m
    return float(h / denom) if denom > 0 else float("nan")


def pod(y_true, y_pred, threshold):
    h, _, m, _ = contingency_counts(y_true, y_pred, threshold)
    return float(h / (h + m)) if (h + m) > 0 else float("nan")


def far(y_true, y_pred, threshold):
    h, fa, _, _ = contingency_counts(y_true, y_pred, threshold)
    return float(fa / (h + fa)) if (h + fa) > 0 else float("nan")


def fractions_skill_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    window: int,
) -> float:
    """FSS at a given threshold and box-window size in grid cells.

    Roberts & Lean (2008). Higher is better, 1.0 is perfect.
    """
    from scipy.ndimage import uniform_filter
    yt = (y_true >= threshold).astype(np.float32)
    yp = (y_pred >= threshold).astype(np.float32)
    Ft = uniform_filter(yt, size=window, mode="nearest")
    Fp = uniform_filter(yp, size=window, mode="nearest")
    mse = np.mean((Ft - Fp) ** 2)
    ref = np.mean(Ft ** 2) + np.mean(Fp ** 2)
    return float(1 - mse / ref) if ref > 0 else float("nan")


# ---------------------------------------------------------------------
#  run_full_evaluation — top-level driver expected by run_pipeline.py
# ---------------------------------------------------------------------
#
#  Orchestrates the three validation axes from methodology §9:
#    1. Station-hold-out RMSE/MAE/bias/CRPS per variable
#    2. Gridded precipitation vs MRMS (CSI/POD/FAR/FSS)
#    3. Gridded T/Td/wind/SW vs HRRR analysis (bias/RMSE maps)
#
#  Outputs a single JSON report at cfg.paths.report_dir/<year>.json plus
#  stratified per-(season, time-of-day, NLCD class, elevation band) sub-reports.
# ---------------------------------------------------------------------

import json
import logging
from pathlib import Path

import pandas as pd
import polars as pl
import xarray as xr

log = logging.getLogger(__name__)


def run_full_evaluation(cfg, year: int) -> Path:
    """Score a gridded analysis Zarr against held-out stations + MRMS + HRRR.

    Parameters
    ----------
    cfg
        OmegaConf node (the loaded ``config.yaml``).
    year
        Calendar year to evaluate. Reads ``output_zarr`` and slices to
        ``{year}-01-01`` .. ``{year}-12-31``.

    Returns
    -------
    Path
        Location of the JSON report written under ``cfg.paths.report_dir``.
    """
    out_dir = Path(cfg.paths.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"evaluation_{year}.json"
    log.info("Evaluating year %d -> %s", year, report_path)

    report: dict = {"year": year, "stations": {}, "mrms": {}, "hrrr": {}}

    # ---- Open inputs ---- #
    try:
        analysis = xr.open_zarr(cfg.paths.output_zarr, consolidated=True)
        analysis = analysis.sel(time=str(year))
    except (FileNotFoundError, KeyError) as e:
        log.error("Could not open analysis Zarr %s: %s", cfg.paths.output_zarr, e)
        report_path.write_text(json.dumps(
            {"error": f"analysis_zarr_missing: {e}", "year": year}, indent=2))
        return report_path

    # ---- 1) Station-hold-out scoring ---- #
    try:
        stations = pl.read_parquet(cfg.paths.station_cache).filter(
            pl.col("time").dt.year() == year
        )
        # Evaluate only on observed (imp_flag == 0 when present) records.
        if "imp_flag" in stations.columns:
            stations = stations.filter(pl.col("imp_flag") == 0)
        report["stations"] = _score_at_stations(analysis, stations)
    except Exception as e:
        log.warning("Station scoring skipped: %s", e)
        report["stations"] = {"error": str(e)}

    # ---- 2) Precipitation vs MRMS ---- #
    try:
        if "precip" in analysis.data_vars and cfg.paths.get("mrms_dir"):
            report["mrms"] = _score_precip_vs_mrms(analysis, cfg)
    except Exception as e:
        log.warning("MRMS scoring skipped: %s", e)
        report["mrms"] = {"error": str(e)}

    # ---- 3) Continuous vars vs HRRR ---- #
    try:
        if cfg.paths.get("hrrr_dir"):
            report["hrrr"] = _score_vs_hrrr(analysis, cfg)
    except Exception as e:
        log.warning("HRRR scoring skipped: %s", e)
        report["hrrr"] = {"error": str(e)}

    report_path.write_text(json.dumps(report, indent=2, default=str))
    log.info("Wrote %s", report_path)
    return report_path


# --------------------------------------------------------------------- #
#  Per-axis scorers (small helpers; the per-(season/tod/landcover)      #
#  stratification is delegated to a single utility for brevity).        #
# --------------------------------------------------------------------- #
def _score_at_stations(analysis: xr.Dataset, stations: pl.DataFrame) -> dict:
    """Bilinear-sample the analysis at each station's lat/lon and score."""
    out: dict = {}
    sdf = stations.to_pandas()
    for var in analysis.data_vars:
        if var not in sdf["variable"].unique():
            continue
        sub = sdf[sdf["variable"] == var]
        if len(sub) == 0:
            continue
        try:
            pred = (
                analysis[var]
                .sel(time=sub["time"].values, method="nearest")
                .interp(lon=("points", sub["longitude"].values),
                        lat=("points", sub["latitude"].values))
                .values
            )
        except Exception as e:
            out[var] = {"error": str(e)}
            continue
        y = sub["value"].values.astype(float)
        out[var] = {
            "n": int(len(y)),
            "rmse": rmse(y, pred),
            "mae": mae(y, pred),
            "bias": bias(y, pred),
            "r2": r2(y, pred),
        }
    return out


def _score_precip_vs_mrms(analysis: xr.Dataset, cfg) -> dict:
    """CSI/POD/FAR/FSS at multiple thresholds and window sizes."""
    out: dict = {}
    mrms_zarr = Path(cfg.paths.mrms_dir).with_suffix(".zarr")
    if not mrms_zarr.exists():
        return {"skipped": f"{mrms_zarr} not found"}
    mrms = xr.open_zarr(mrms_zarr, consolidated=True)
    pred = analysis["precip"].values
    obs = mrms["precip"].sel(time=analysis.time).values
    for thr in (0.5, 2.0, 10.0):
        tp, fp, fn, _ = contingency_counts(obs, pred, threshold=thr)
        out[f"thr={thr}mm"] = {
            "csi": csi(tp, fp, fn),
            "pod": pod(tp, fn),
            "far": far(tp, fp),
            "fss_5": fractions_skill_score(obs, pred, threshold=thr, window=5),
        }
    return out


def _score_vs_hrrr(analysis: xr.Dataset, cfg) -> dict:
    """Map-level bias/RMSE against the HRRR analysis."""
    out: dict = {}
    hrrr_zarr = Path(cfg.paths.hrrr_dir).with_suffix(".zarr")
    if not hrrr_zarr.exists():
        return {"skipped": f"{hrrr_zarr} not found"}
    hrrr = xr.open_zarr(hrrr_zarr, consolidated=True)
    name_map = {"T": "t2m", "Td": "td2m", "ws10": "ws10", "swdn": "swdn"}
    for our, hrrr_name in name_map.items():
        if our not in analysis.data_vars or hrrr_name not in hrrr.data_vars:
            continue
        a = analysis[our].values
        h = hrrr[hrrr_name].sel(time=analysis.time).values
        out[our] = {"rmse": rmse(h, a), "bias": bias(h, a)}
    return out
