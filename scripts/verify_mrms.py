#!/usr/bin/env python
"""
verify_mrms.py
==============

Verify the gridded precipitation ANALYSIS against MRMS gauge-corrected radar QPE.
This is the paper-1 precip-verification result.

Inputs
------
* Analysis zarr : outputs/precip_analysis/precip_analysis_hourly_{year}.zarr
    var precip_analysis_mm_hr, dims (time, y, x), native 500m Lambert grid, with
    2-D lat/lon coords. Hourly accumulation in mm. (May be strided in time.)
* MRMS netCDF   : data/cache/mrms/mrms_qpe_{year}.nc
    var qpe_01h_mm, dims (time, latitude, longitude), 1km regular lat/lon grid.
    Hourly accumulation in mm. lat DESCENDING (39.94->35.71), lon ascending.

Both are hourly mm accumulation -> directly comparable, no unit conversion.

Method
------
1. Time-align: intersect analysis times with MRMS times (analysis may be strided).
2. Regrid analysis -> MRMS grid by BLOCK-MEAN in geographic space: each MRMS
   lat/lon cell receives the mean of all native-500m analysis cells whose centers
   fall in it. This keeps the radar truth untouched (we upscale the finer analysis
   to the coarser truth grid, faithful to the model's training resolution). The
   cell->MRMS-bin mapping is computed ONCE (grids are static) and reused per hour.
3. Mask: only evaluate MRMS cells with valid (finite, >= 0) QPE that also received
   >=1 analysis cell (radar coverage ∩ analysis domain).
4. Metrics:
   * continuous: RMSE, bias (analysis - MRMS), MAE, correlation over wet-or-dry.
   * categorical POD/FAR/CSI at thresholds 0.1, 1, 5, 10 mm/hr (a cell counts as
     "event" if precip >= threshold; hit/miss/false-alarm from the 2x2 table).
   Computed pooled over all cells x hours (the standard gridded-verification pool).

Usage
-----
  python scripts/verify_mrms.py --year 2025
  python scripts/verify_mrms.py --year 2025 --thresholds 0.1 1 5 10 --out reports/
"""

from __future__ import annotations
import argparse, json, logging, sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("verify_mrms")

ANALYSIS_DIR = ROOT / "outputs" / "precip_analysis"
MRMS_DIR = ROOT / "data" / "cache" / "mrms"
REPORT_DIR = ROOT / "outputs" / "reports"


def build_regrid_index(an_lat2d, an_lon2d, mrms_lat, mrms_lon):
    """Map each native analysis cell to a flat MRMS cell index via lat/lon bin
    edges. Returns (flat_mrms_idx per analysis cell, n_mrms_cells, valid mask of
    analysis cells that fall inside the MRMS bbox). Computed once; grids static.

    MRMS lat is DESCENDING and lon ascending; we build monotonic bin edges for
    np.digitize regardless of direction.
    """
    ny_m, nx_m = mrms_lat.size, mrms_lon.size

    # cell centers -> we need bin EDGES. MRMS is a regular grid; derive edges by
    # midpoints, extended at the ends by half a step.
    def edges(centers):
        c = np.asarray(centers, np.float64)
        mid = 0.5 * (c[:-1] + c[1:])
        first = c[0] - (mid[0] - c[0])
        last = c[-1] + (c[-1] - mid[-1])
        return np.concatenate([[first], mid, [last]])

    lat_e = edges(mrms_lat)   # length ny_m+1, may be descending
    lon_e = edges(mrms_lon)   # length nx_m+1, ascending

    # np.digitize needs increasing bins; handle descending lat by flipping.
    lat_desc = lat_e[0] > lat_e[-1]
    if lat_desc:
        lat_e_inc = lat_e[::-1]
    else:
        lat_e_inc = lat_e

    alat = an_lat2d.ravel().astype(np.float64)
    alon = an_lon2d.ravel().astype(np.float64)

    # bin each analysis cell center into MRMS row/col
    row_inc = np.digitize(alat, lat_e_inc) - 1        # 0..ny_m-1 in increasing-lat frame
    col = np.digitize(alon, lon_e) - 1                 # 0..nx_m-1
    # convert increasing-lat row back to the original (descending) MRMS row order
    if lat_desc:
        row = (ny_m - 1) - row_inc
    else:
        row = row_inc

    inside = (row >= 0) & (row < ny_m) & (col >= 0) & (col < nx_m)
    flat = np.full(alat.shape, -1, np.int64)
    flat[inside] = row[inside] * nx_m + col[inside]
    return flat, ny_m * nx_m, inside


def regrid_hour(an_field_flat, flat_idx, inside, n_mrms):
    """Block-mean one analysis hour (flattened native cells) onto the MRMS grid.
    Returns (regridded flat array of len n_mrms, count per MRMS cell)."""
    vals = an_field_flat[inside]
    dst = flat_idx[inside]
    sums = np.bincount(dst, weights=vals, minlength=n_mrms)
    cnts = np.bincount(dst, minlength=n_mrms)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    return mean, cnts


def categorical(pred, obs, thr):
    """POD/FAR/CSI + counts for one threshold over paired (pred, obs) arrays."""
    p = pred >= thr
    o = obs >= thr
    hits = int(np.sum(p & o))
    miss = int(np.sum(~p & o))
    fa = int(np.sum(p & ~o))
    pod = hits / (hits + miss) if (hits + miss) else np.nan
    far = fa / (hits + fa) if (hits + fa) else np.nan
    csi = hits / (hits + miss + fa) if (hits + miss + fa) else np.nan
    return dict(threshold=thr, hits=hits, misses=miss, false_alarms=fa,
                POD=pod, FAR=far, CSI=csi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--analysis", default=None, help="override analysis zarr path")
    ap.add_argument("--mrms", default=None, help="override MRMS netCDF path")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 1.0, 5.0, 10.0])
    ap.add_argument("--out", default=str(REPORT_DIR))
    ap.add_argument("--min-coverage", type=float, default=0.0,
                    help="min MRMS QPE to count a cell as valid coverage (mm); default 0 keeps dry cells")
    args = ap.parse_args()

    an_path = Path(args.analysis) if args.analysis else ANALYSIS_DIR / f"precip_analysis_hourly_{args.year}.zarr"
    mr_path = Path(args.mrms) if args.mrms else MRMS_DIR / f"mrms_qpe_{args.year}.nc"
    if not an_path.exists():
        log.error("analysis not found: %s", an_path); sys.exit(2)
    if not mr_path.exists():
        log.error("MRMS not found: %s", mr_path); sys.exit(2)

    log.info("analysis: %s", an_path)
    log.info("MRMS:     %s", mr_path)
    an = xr.open_zarr(an_path)
    mr = xr.open_dataset(mr_path)
    an_da = an["precip_analysis_mm_hr"]
    mr_da = mr["qpe_01h_mm"]

    an_lat2d = an["lat"].values
    an_lon2d = an["lon"].values
    mrms_lat = mr["latitude"].values
    mrms_lon = mr["longitude"].values

    # ---- one-time regrid index (analysis native cells -> MRMS cells) ----
    flat_idx, n_mrms, inside = build_regrid_index(an_lat2d, an_lon2d, mrms_lat, mrms_lon)
    log.info("regrid index: %d/%d analysis cells fall inside MRMS bbox",
             int(inside.sum()), inside.size)

    # ---- time alignment (analysis may be strided) ----
    an_times = an_da["time"].values.astype("datetime64[h]")
    mr_times = mr_da["time"].values.astype("datetime64[h]")
    common = np.intersect1d(an_times, mr_times)
    if common.size == 0:
        log.error("no overlapping timestamps between analysis and MRMS"); sys.exit(3)
    log.info("time overlap: %d hours (analysis %d, MRMS %d)",
             common.size, an_times.size, mr_times.size)

    an_ti = {t: i for i, t in enumerate(an_times)}
    mr_ti = {t: i for i, t in enumerate(mr_times)}

    # ---- accumulate paired (analysis, MRMS) values over all hours x cells ----
    all_pred, all_obs = [], []
    ny_m, nx_m = mrms_lat.size, mrms_lon.size
    for hi, t in enumerate(common):
        a_field = an_da.isel(time=an_ti[t]).values.ravel().astype(np.float64)
        a_reg, cnt = regrid_hour(a_field, flat_idx, inside, n_mrms)   # (n_mrms,)
        o_field = mr_da.isel(time=mr_ti[t]).values.ravel().astype(np.float64)  # (n_mrms,)

        # valid where: MRMS finite & >= min-coverage, analysis got >=1 cell
        valid = np.isfinite(o_field) & (o_field >= args.min_coverage) & (cnt > 0) & np.isfinite(a_reg)
        all_pred.append(a_reg[valid])
        all_obs.append(o_field[valid])
        if (hi + 1) % 200 == 0:
            log.info("  paired %d/%d hours", hi + 1, common.size)

    pred = np.concatenate(all_pred)
    obs = np.concatenate(all_obs)
    n = pred.size
    log.info("paired samples: %d (cells x hours)", n)
    if n == 0:
        log.error("no valid paired samples"); sys.exit(4)

    # ---- continuous metrics ----
    err = pred - obs
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    mae = float(np.mean(np.abs(err)))
    # correlation (guard zero variance)
    if pred.std() > 0 and obs.std() > 0:
        corr = float(np.corrcoef(pred, obs)[0, 1])
    else:
        corr = np.nan
    # wet-only RMSE (either wet at 0.1mm) -- precip skill is dominated by dry cells
    wet = (pred >= 0.1) | (obs >= 0.1)
    rmse_wet = float(np.sqrt(np.mean((err[wet])**2))) if wet.any() else np.nan

    # ---- categorical metrics ----
    cats = [categorical(pred, obs, thr) for thr in args.thresholds]

    report = {
        "year": args.year,
        "analysis": str(an_path),
        "mrms": str(mr_path),
        "n_hours": int(common.size),
        "n_paired_samples": int(n),
        "continuous": {"RMSE": rmse, "bias_analysis_minus_mrms": bias,
                       "MAE": mae, "correlation": corr, "RMSE_wet_0.1mm": rmse_wet,
                       "mean_analysis": float(pred.mean()), "mean_mrms": float(obs.mean())},
        "categorical": cats,
    }

    Path(args.out).mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out) / f"mrms_verification_{args.year}.json"
    out_json.write_text(json.dumps(report, indent=2))

    # ---- console summary ----
    print("\n" + "=" * 66)
    print(f" MRMS VERIFICATION -- {args.year}   ({n:,} cell-hours, {common.size} hours)")
    print("=" * 66)
    print(f"  RMSE            : {rmse:.4f} mm")
    print(f"  bias (an-mrms)  : {bias:+.4f} mm")
    print(f"  MAE             : {mae:.4f} mm")
    print(f"  correlation     : {corr:.4f}")
    print(f"  RMSE (wet>=0.1) : {rmse_wet:.4f} mm")
    print(f"  mean analysis   : {pred.mean():.4f} mm   mean MRMS: {obs.mean():.4f} mm")
    print("  " + "-" * 62)
    print(f"  {'thresh':>8} {'POD':>7} {'FAR':>7} {'CSI':>7}   {'hits':>8} {'miss':>8} {'FA':>8}")
    for c in cats:
        print(f"  {c['threshold']:>6.1f}mm {c['POD']:>7.3f} {c['FAR']:>7.3f} {c['CSI']:>7.3f}"
              f"   {c['hits']:>8d} {c['misses']:>8d} {c['false_alarms']:>8d}")
    print("=" * 66)
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
