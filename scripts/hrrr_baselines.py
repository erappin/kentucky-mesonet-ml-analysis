#!/usr/bin/env python
"""
hrrr_baselines.py
=================

Classical baselines for the paper's comparison table: for each variable, produce
the HRRR-derived prediction at each held-out station-hour two ways --

  NN  (nearest-neighbor)        : the HRRR field sampled at the station's nearest
                                  grid cell (i.e. raw HRRR interpolated to the
                                  station by nearest cell). No station obs used.
  OI  (optimal interpolation)   : HRRR background at the station cell + a
                                  statistically-weighted correction from the
                                  HELD-IN station innovations (obs - HRRR_background)
                                  using an isotropic Gaussian background-error
                                  covariance. The held-out station is excluded
                                  (LOO), so this matches the ML members' protocol.

One CSV per variable: outputs/reports/baseline_<var>_<years>.csv
columns: station_id, time, lat, lon, elev_m, y_true, hrrr_nn, hrrr_oi

Evaluated LOO at held-out stations over the requested years so the numbers are
directly comparable to preds_<var>_..._lgbm/hrrr/diffusion parquets.

VARIABLE -> HRRR FIELD MAP (cube fields: t2m d2m sp u10 v10 tcc dswrf q2m hpbl):
  temperature      -> t2m
  dewpoint         -> d2m
  pressure         -> sp
  solar_radiation  -> dswrf
  wind_speed       -> sqrt(u10^2 + v10^2)   (derived magnitude)
  precipitation    -> *** NO HRRR FIELD in the 9-field cube *** -> OBS-ONLY baseline:
                      NN = nearest held-in station's observed value; OI = obs
                      interpolated over a constant (held-in mean) background. These
                      do NOT use HRRR (note in the baseline-table caption). A true
                      HRRR precip baseline waits for paper 2 (add APCP/PRATE to cube).

INTERFACE NOTE (the one thing to verify): this script reads the RAW (physical)
HRRR cube. It uses TileDataset's already-loaded HRRR accessor so it does not
reimplement cube I/O. If the accessor names below differ in your repo, fix the
two marked lines in `hrrr_field_grid()` -- everything else is standard.

Run (CPU is fine; this is interpolation, not GPU work) -- in tmux:
  source ~/miniforge3/etc/profile.d/conda.sh
  set +u; conda activate mesonet-interp; set -u
  cd ~/mesonet_interpolation
  python scripts/hrrr_baselines.py --years 2024 2025 \
      --variables temperature dewpoint pressure solar_radiation wind_speed
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"
HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"
REPORT_DIR = ROOT / "outputs" / "reports"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("hrrr_baselines")

# user-facing variable name -> (mesonet target variable, HRRR field expression)
# HRRR field expression is either a single cube field, or ('mag', f1, f2) for a
# derived magnitude (wind speed).
VAR_MAP = {
    "temperature":     ("air_temperature", "t2m"),
    "dewpoint":        ("dew_point",       "d2m"),
    "pressure":        ("station_pressure","sp"),
    "solar_radiation": ("solar_radiation", "dswrf"),
    "wind_speed":      ("wind_u",          ("mag", "u10", "v10")),  # target var only used for obs
    "precipitation":   ("precip",          "OBS_ONLY"),             # NO HRRR field -> obs-only NN/OI
}

HRRR_FIELDS = ["t2m", "d2m", "sp", "u10", "v10", "tcc", "dswrf", "q2m", "hpbl"]


def _hrrr_to_station_units(field_name, arr):
    """Convert raw HRRR physical units to the station units the obs/CSV use.
    HRRR t2m/d2m are KELVIN -> degC; sp is PASCALS -> hPa. (Matches the
    conversion TileDataset._hrrr_tile applies before forming the residual.)
    dswrf, u10, v10 are already in station-compatible units."""
    if field_name in ("t2m", "d2m"):
        return arr - 273.15
    if field_name == "sp":
        return arr / 100.0
    return arr


def hrrr_field_grid(ds, field_name, t):
    """Return the HRRR field `field_name` on the analysis grid for hour t in
    STATION units, shape (ny, nx). Reuses TileDataset's own cube access:
      ds._hrrr_tset[np.datetime64(t,'ns')] -> time index
      ds._hrrr_timestep(ti)                -> {field: (ny,nx) raw physical}
    then converts raw HRRR units (K, Pa) to station units (degC, hPa)."""
    tkey = np.datetime64(t, "ns")
    ti = ds._hrrr_tset.get(tkey)
    if ti is None:
        return None                      # hour not in cube
    full = ds._hrrr_timestep(ti)         # {field: (ny,nx) physical float32}, cached
    return _hrrr_to_station_units(field_name, full[field_name].astype(np.float64))


def hrrr_field_at_points(ds, field_expr, t, rcs):
    """Vectorized: physical (station-unit) HRRR values at a list of (r,c) cells
    for hour t. Returns None if the hour is absent from the cube."""
    if isinstance(field_expr, tuple) and field_expr[0] == "mag":
        g1 = hrrr_field_grid(ds, field_expr[1], t)
        g2 = hrrr_field_grid(ds, field_expr[2], t)
        if g1 is None or g2 is None:
            return None
        g = np.hypot(g1, g2)
    else:
        g = hrrr_field_grid(ds, field_expr, t)
        if g is None:
            return None
    return np.array([g[r, c] for (r, c) in rcs], np.float64)


def station_cell(ds, sid):
    """Grid (row, col) of a station's nearest cell."""
    sx, sy = ds.sta_xy[sid]
    r, c = ds.grid.lonlat_to_indices(
        *ds.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
    return int(r[0]), int(c[0])


def oi_predict(held_in_xy, innovations, target_xy, length_scale, obs_err_var, bg_var):
    """Optimal interpolation at one target point.

    analysis = background + K (y - H background),  K from isotropic Gaussian
    background-error covariance. Here innovations = obs - HRRR_bg at held-in
    stations; the returned correction is added to the HRRR background at the
    target (done by the caller).

    held_in_xy : (M,2) projected coords of held-in stations
    innovations: (M,)   obs - background at those stations
    target_xy  : (2,)   projected coord of the held-out station
    length_scale: correlation length (same units as xy, i.e. metres)
    obs_err_var : observation error variance (R diagonal)
    bg_var      : background error variance (B scale)
    """
    M = held_in_xy.shape[0]
    if M == 0:
        return 0.0
    # B among held-in stations
    d2 = np.sum((held_in_xy[:, None, :] - held_in_xy[None, :, :]) ** 2, axis=-1)
    B = bg_var * np.exp(-0.5 * d2 / length_scale**2)
    # b: covariance between target and held-in
    dt2 = np.sum((held_in_xy - target_xy[None, :]) ** 2, axis=-1)
    b = bg_var * np.exp(-0.5 * dt2 / length_scale**2)
    # weights = (B + R)^-1 innovations ; correction = b . weights
    A = B + obs_err_var * np.eye(M)
    try:
        w = np.linalg.solve(A, innovations)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, innovations, rcond=None)[0]
    return float(b @ w)


def run_variable(user_var, years, stride, length_scale, obs_err_var, bg_var):
    mesonet_var, field_expr = VAR_MAP[user_var]
    obs_only = (field_expr == "OBS_ONLY")
    if obs_only:
        log.info("%s: OBS-ONLY baseline (no HRRR field in the cube). NN = nearest held-in "
                 "station's obs; OI = obs interpolated with a constant background (held-in mean). "
                 "These do NOT use HRRR -- note this in the paper's baseline-table caption.",
                 user_var)

    grid = GridSpec()
    rows = []
    for y in years:
        times = np.arange(f"{y}-01-01T00", f"{y+1}-01-01T00",
                          np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
        cfg = TileDatasetConfig(variable=mesonet_var, use_hrrr=True, tile=256, samples_per_epoch=1)
        ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="test", hrrr_zarr=HRRR_ZARR)

        all_t = [t for t in times if ds._by_time.get(np.datetime64(t, "h")) is not None]
        if stride > 1:
            all_t = all_t[::stride]
        log.info("%s %d: %d hours (stride=%d)", user_var, y, len(all_t), stride)

        sta_xy = {sid: np.array(ds.sta_xy[sid], np.float64) for sid in ds.sta_xy}

        for t in all_t:
            tnp = np.datetime64(t, "h")
            keep = ds._by_time.get(tnp)
            if not keep or len(keep) < 2:
                continue
            cells = {sid: station_cell(ds, sid) for sid, _ in keep}
            sids = [sid for sid, _ in keep]
            obs_by_sid = {sid: float(val) for sid, val in keep}

            if obs_only:
                # constant background = mean of held-in obs (computed per held-out below);
                # NN = nearest held-in station's obs (a KDTree over held-in coords).
                bg_by_sid = None
            else:
                rcs = [cells[sid] for sid in sids]
                bg = hrrr_field_at_points(ds, field_expr, tnp, rcs)        # (K,) physical
                if bg is None:
                    continue   # hour not in HRRR cube -> skip (can't form NN/OI background)
                bg_by_sid = {sid: bg[i] for i, sid in enumerate(sids)}

            for held_out_sid, held_out_val in keep:
                ro, co = cells[held_out_sid]
                # build held-in set (leakage guard)
                hi_sids = [sid for sid, _ in keep if sid != held_out_sid]
                if not hi_sids:
                    continue
                hi_xy = np.array([sta_xy[sid] for sid in hi_sids])
                tgt_xy = sta_xy[held_out_sid]

                if obs_only:
                    # NN = nearest held-in station's observed value
                    d = np.sum((hi_xy - tgt_xy[None, :]) ** 2, axis=1)
                    nn = obs_by_sid[hi_sids[int(np.argmin(d))]]
                    # constant background = held-in mean; innovations = obs - bg_const
                    bg_const = float(np.mean([obs_by_sid[s] for s in hi_sids]))
                    innov = np.array([obs_by_sid[s] - bg_const for s in hi_sids])
                    corr = oi_predict(hi_xy, innov, tgt_xy, length_scale, obs_err_var, bg_var)
                    oi = bg_const + corr
                else:
                    # NN = HRRR background at the held-out cell (uses NO obs)
                    nn = bg_by_sid[held_out_sid]
                    innov = np.array([obs_by_sid[s] - bg_by_sid[s] for s in hi_sids])
                    corr = oi_predict(hi_xy, innov, tgt_xy, length_scale, obs_err_var, bg_var)
                    oi = nn + corr

                lo, la = ds.sta_lonlat.get(held_out_sid, (np.nan, np.nan))
                rows.append((str(held_out_sid), tnp.astype("datetime64[ns]"),
                             float(la), float(lo),
                             float(ds.sta_elev.get(held_out_sid, np.nan)),
                             float(held_out_val), float(nn), float(oi)))

    if not rows:
        log.warning("%s: no rows produced.", user_var); return None

    yt = np.array([r[5] for r in rows]); nn = np.array([r[6] for r in rows]); oi = np.array([r[7] for r in rows])
    def _m(p):
        e = p - yt; rmse = float(np.sqrt(np.mean(e**2))); bias = float(np.mean(e))
        return rmse, bias, float(np.sqrt(max(0.0, rmse**2 - bias**2)))
    nn_r, nn_b, nn_bf = _m(nn); oi_r, oi_b, oi_bf = _m(oi)
    log.info("%s (n=%d): NN RMSE=%.4f bias=%.4f bf=%.4f | OI RMSE=%.4f bias=%.4f bf=%.4f",
             user_var, len(rows), nn_r, nn_b, nn_bf, oi_r, oi_b, oi_bf)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ylabel = f"{years[0]}-{years[-1]}"
    out = REPORT_DIR / f"baseline_{user_var}_{ylabel}.csv"
    pl.DataFrame({
        "station_id": [r[0] for r in rows],
        "time":       [r[1] for r in rows],
        "lat":        [r[2] for r in rows],
        "lon":        [r[3] for r in rows],
        "elev_m":     [r[4] for r in rows],
        "y_true":     [r[5] for r in rows],
        "hrrr_nn":    [r[6] for r in rows],
        "hrrr_oi":    [r[7] for r in rows],
    }).with_columns(pl.col("time").cast(pl.Datetime("ns"), strict=False)).write_csv(str(out))
    log.info("wrote %s (%d rows)", out.name, len(rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variables", nargs="+",
                    default=["temperature", "dewpoint", "pressure", "solar_radiation",
                             "wind_speed", "precipitation"],
                    choices=list(VAR_MAP.keys()))
    ap.add_argument("--years", nargs="+", type=int, default=[2024, 2025])
    ap.add_argument("--stride", type=int, default=1,
                    help="evaluate every Nth hour (1=full dense; classical baselines are CHEAP so "
                         "full dense is fine, but stride matches the diffusion rows if needed).")
    ap.add_argument("--length-scale", type=float, default=60000.0,
                    help="OI correlation length in metres (default 60 km; tune per variable).")
    ap.add_argument("--obs-err-var", type=float, default=0.5,
                    help="OI observation-error variance R (default 0.5; raise to trust obs less).")
    ap.add_argument("--bg-var", type=float, default=2.0,
                    help="OI background-error variance scale B (default 2.0).")
    args = ap.parse_args()

    log.info("variables=%s years=%s stride=%d | OI L=%.0fm R=%.2f B=%.2f",
             args.variables, args.years, args.stride, args.length_scale, args.obs_err_var, args.bg_var)
    written = []
    for v in args.variables:
        out = run_variable(v, args.years, args.stride, args.length_scale, args.obs_err_var,
                           args.bg_var)
        if out:
            written.append(out)
    log.info("DONE. wrote %d CSV(s): %s", len(written), ", ".join(p.name for p in written))


if __name__ == "__main__":
    main()
