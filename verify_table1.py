#!/usr/bin/env python
"""
verify_table1.py
================

Recompute every cell of Table 1 from the leave-station-out prediction parquets
and compare against the values printed in the manuscript.

Metric definitions follow section 2g of the manuscript:

    raw RMSE       = sqrt( mean( (pred - obs)^2 ) )
    bias           = mean( pred - obs )
    bias-free RMSE = sqrt( RMSE^2 - bias^2 )

Both are computed by pooling ALL held-out station-hours for the variable, which
is a single domain-wide offset. This is deliberately different from the
per-station convention in elevation_stratification_rh.py; the two are not
expected to agree, and the caption of Figure 3 says so.

Table 1 columns checked:
    Base        raw RMSE, station-and-terrain configuration
    HRRR        raw RMSE, HRRR-covariate configuration
    dRaw        HRRR minus Base, raw
    dBias-free  HRRR minus Base, bias-free

Also checked:
    held-out station-hours per variable  (manuscript: roughly 6.5e5)
    station count                        (manuscript: 80 of 86)
    station elevation range              (manuscript: 105 to 1229 m)

Usage:
    python verify_table1.py --reports outputs/reports --year 2024

    # loosen the match tolerance, or point at different tags
    python verify_table1.py --reports outputs/reports --atol-frac 0.01 \
        --base-tag base --hrrr-tag hrrr
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd


def read_parquet(path):
    """Read via polars when available.

    pandas 3.0 with pyarrow 24 mislabels timestamp[ns] columns as microseconds,
    which puts timestamps in year 55969. This module never uses the time column,
    but reading through polars keeps the tool safe if that changes.
    """
    try:
        import polars as pl
        return pl.read_parquet(path).to_pandas()
    except Exception:
        return pd.read_parquet(path)

# As printed in the manuscript. Base and HRRR are RAW RMSE; the deltas carry
# their own convention. None means the manuscript does not print that cell.
TABLE1 = {
    # variable            base     hrrr     d_raw    d_biasfree
    "relative_humidity": (6.022,   5.865,  -0.157,  -0.317),
    "wind_v":            (0.759,   0.690,  -0.069,  -0.068),
    "wind_u":            (0.727,   0.675,  -0.052,  -0.056),
    "dew_point":         (0.931,   0.936,  +0.005,  -0.042),
    "station_pressure":  (0.394,   0.407,  +0.013,  -0.005),
    "air_temperature":   (0.905,   0.924,  +0.019,  +0.003),
    "solar_radiation":   (48.71,  49.10,   +0.384,  +0.374),
}

# The §3c sentence "a statistical tie at 0.905 versus 0.908" is a BIAS-FREE
# pair, printed nowhere in Table 1. Checked separately.
SEC3C_TEMP_BIASFREE = (0.905, 0.908)

ORDER = ["relative_humidity", "wind_v", "wind_u", "dew_point",
         "station_pressure", "air_temperature", "solar_radiation"]


def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    for c in cands:
        for lc, orig in low.items():
            if c in lc:
                return orig
    return None


def metrics(df, obs_c, pred_c):
    """Pooled raw RMSE, bias, and bias-free RMSE over every row."""
    r = (df[pred_c] - df[obs_c]).to_numpy(dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return np.nan, np.nan, np.nan, 0
    mse = float(np.mean(r ** 2))
    bias = float(np.mean(r))
    rmse = float(np.sqrt(mse))
    inner = mse - bias ** 2
    bf = float(np.sqrt(inner)) if inner > 0 else np.nan
    return rmse, bias, bf, r.size


def path_for(reports, var, year, tag):
    return os.path.join(
        reports, f"preds_{var}_{year}-01-01_{year+1}-01-01_{tag}.parquet")


def verdict(got, want, atol_frac, atol_abs):
    if want is None or not np.isfinite(got):
        return "     "
    tol = max(atol_abs, atol_frac * abs(want))
    return "  OK " if abs(got - want) <= tol else " MISS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="outputs/reports")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--base-tag", default="base")
    ap.add_argument("--hrrr-tag", default="hrrr")
    ap.add_argument("--obs-col", default=None)
    ap.add_argument("--pred-col", default=None)
    ap.add_argument("--station-col", default=None)
    ap.add_argument("--elev-col", default=None)
    ap.add_argument("--atol-frac", type=float, default=0.005,
                    help="relative tolerance, default 0.5%%")
    ap.add_argument("--atol-abs", type=float, default=0.0015,
                    help="absolute floor on the tolerance, covers rounding "
                         "of the printed values")
    args = ap.parse_args()

    rows = []
    stations_seen, elev_lo, elev_hi = set(), np.inf, -np.inf
    missing = []

    for var in ORDER:
        pb = path_for(args.reports, var, args.year, args.base_tag)
        ph = path_for(args.reports, var, args.year, args.hrrr_tag)
        if not (os.path.exists(pb) and os.path.exists(ph)):
            missing.append(var)
            continue
        db, dh = read_parquet(pb), read_parquet(ph)

        obs_c = args.obs_col or pick(db.columns, "y_true", "obs", "truth")
        pred_c = args.pred_col or pick(db.columns, "y_pred", "pred")
        sta_c = args.station_col or pick(db.columns, "station_id", "station")
        elev_c = args.elev_col or pick(db.columns, "elev_m", "elev")
        if obs_c is None or pred_c is None:
            print(f"{var}: cannot detect obs/pred columns in {os.path.basename(pb)}; "
                  f"columns are {list(db.columns)}")
            continue

        b_rmse, b_bias, b_bf, n_b = metrics(db, obs_c, pred_c)
        h_rmse, h_bias, h_bf, n_h = metrics(dh, obs_c, pred_c)

        if sta_c:
            stations_seen |= set(db[sta_c].unique())
        if elev_c:
            e = pd.to_numeric(db[elev_c], errors="coerce").dropna()
            if len(e):
                elev_lo = min(elev_lo, float(e.min()))
                elev_hi = max(elev_hi, float(e.max()))

        rows.append(dict(variable=var,
                         base=b_rmse, hrrr=h_rmse,
                         d_raw=h_rmse - b_rmse,
                         base_bf=b_bf, hrrr_bf=h_bf,
                         d_bf=h_bf - b_bf,
                         base_bias=b_bias, hrrr_bias=h_bias,
                         n_base=n_b, n_hrrr=n_h))

    if not rows:
        sys.exit(f"no parquets found under {args.reports} for {args.year}; "
                 f"check --reports, --year, --base-tag, --hrrr-tag")

    print("=" * 100)
    print(f"TABLE 1 CHECK  ({args.year}, pooled station-hours, "
          f"domain-wide offset)   tol = max({args.atol_abs}, "
          f"{args.atol_frac:.1%} of printed)")
    print("=" * 100)
    hdr = (f"{'variable':19s}{'Base':>9s}{'':5s}{'HRRR':>9s}{'':5s}"
           f"{'dRaw':>9s}{'':5s}{'dBias-free':>11s}{'':5s}")
    print(hdr)
    n_miss = 0
    for r in rows:
        want = TABLE1.get(r["variable"], (None, None, None, None))
        cells = [(r["base"], want[0]), (r["hrrr"], want[1]),
                 (r["d_raw"], want[2]), (r["d_bf"], want[3])]
        line = f"{r['variable']:19s}"
        for (got, wnt), w in zip(cells, (9, 9, 9, 11)):
            v = verdict(got, wnt, args.atol_frac, args.atol_abs)
            n_miss += v.strip() == "MISS"
            line += f"{got:{w}.4f}{v:5s}"
        print(line)
        if any(verdict(g, w, args.atol_frac, args.atol_abs).strip() == "MISS"
               for g, w in cells):
            print(f"{'':19s} printed: base={want[0]} hrrr={want[1]} "
                  f"dRaw={want[2]} dBF={want[3]}")

    print()
    print("supporting values (not all printed in Table 1):")
    print(f"{'variable':19s}{'base bias':>11s}{'hrrr bias':>11s}"
          f"{'base BF':>10s}{'hrrr BF':>10s}{'hours':>12s}")
    for r in rows:
        print(f"{r['variable']:19s}{r['base_bias']:11.4f}{r['hrrr_bias']:11.4f}"
              f"{r['base_bf']:10.4f}{r['hrrr_bf']:10.4f}{r['n_base']:12,d}")

    # ---- §3c air temperature sentence, which quotes a bias-free pair
    at = next((r for r in rows if r["variable"] == "air_temperature"), None)
    if at:
        w0, w1 = SEC3C_TEMP_BIASFREE
        ok0 = abs(at["base_bf"] - w0) <= max(args.atol_abs, args.atol_frac * w0)
        ok1 = abs(at["hrrr_bf"] - w1) <= max(args.atol_abs, args.atol_frac * w1)
        print()
        print("section 3c, air temperature 'statistical tie':")
        print(f"  printed  base_bf={w0}  hrrr_bf={w1}")
        print(f"  computed base_bf={at['base_bf']:.4f}  "
              f"hrrr_bf={at['hrrr_bf']:.4f}   "
              f"{'OK' if (ok0 and ok1) else 'MISS'}")
        if abs(at["base"] - w0) < 1e-3:
            print("  NOTE: the printed 0.905 equals the Table 1 Base raw RMSE "
                  "as well, so the sentence reads ambiguously; consider "
                  "labelling it explicitly as bias-free.")

    # ---- sample and station claims
    print()
    hours = [r["n_base"] for r in rows]
    print(f"held-out station-hours per variable: "
          f"min {min(hours):,d}  median {int(np.median(hours)):,d}  "
          f"max {max(hours):,d}   (manuscript: roughly 650,000)")
    if stations_seen:
        print(f"distinct stations across variables : {len(stations_seen)}   "
              f"(manuscript: 80 of 86)")
    if np.isfinite(elev_lo):
        print(f"station elevation range            : "
              f"{elev_lo:.0f} to {elev_hi:.0f} m   "
              f"(manuscript: 105 to 1229 m)")
    if missing:
        print(f"\nno parquet pair found for: {missing}")

    print()
    print(f"RESULT: {n_miss} mismatched cell(s) out of {4 * len(rows)}")
    return 1 if n_miss else 0


if __name__ == "__main__":
    sys.exit(main())
