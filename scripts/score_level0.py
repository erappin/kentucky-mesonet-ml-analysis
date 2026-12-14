#!/usr/bin/env python
"""Level-0 scorecard -- LightGBM vs U-Net leave-station-out skill, side by side.

Reads the per-variable prediction parquets for a given year and prints RMSE,
bias, and bias-free RMSE (sqrt(RMSE^2 - bias^2), the project's primary metric)
for the LightGBM member next to the U-Net (HRRR-covariate) member. Flags any
LightGBM result that looks implausible relative to the U-Net, so a single
badly-trained variable is caught immediately instead of buried in nine logs.

Run automatically by run_lightgbm_b1.sh at the end of the batch, or standalone:
  python scripts/score_level0.py                 # 2024
  python scripts/score_level0.py --year 2025
  python scripts/score_level0.py --year 2024 --year2 2025
"""

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    import polars as pl
except ImportError as ex:
    sys.stderr.write(f"ERROR: needs numpy+polars ({ex}). conda activate mesonet-interp\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
VARS = ["air_temperature", "dew_point", "relative_humidity", "station_pressure",
        "solar_radiation", "wind_u", "wind_v", "precip", "wind_gust_5min"]
QUANTILE_VARS = {"precip", "wind_gust_5min"}


def metrics(path):
    """RMSE, bias, bias-free RMSE, n from a preds parquet (None if absent)."""
    if not path.exists():
        return None
    df = pl.read_parquet(str(path), columns=["y_true", "y_pred"])
    e = (df["y_pred"] - df["y_true"]).to_numpy()
    rmse = float(np.sqrt(np.mean(e ** 2)))
    bias = float(np.mean(e))
    bf = float(np.sqrt(max(rmse ** 2 - bias ** 2, 0.0)))
    return dict(rmse=rmse, bias=bias, bf=bf, n=len(e))


def ppath(var, year, tag):
    s, e = f"{year}-01-01", f"{year + 1}-01-01"
    return REPORT_DIR / f"preds_{var}_{s}_{e}_{tag}.parquet"


def score_year(year):
    print(f"\nLEVEL-0 SCORECARD  --  {year} leave-station-out")
    print("=" * 92)
    print(f"{'variable':20s} {'n':>9s} | {'LightGBM':^22s} | {'U-Net (HRRR)':^22s} | flag")
    print(f"{'':20s} {'':>9s} | {'RMSE':>7s} {'bias':>7s} {'bf':>6s} | "
          f"{'RMSE':>7s} {'bias':>7s} {'bf':>6s} |")
    print("-" * 92)
    for v in VARS:
        lg = metrics(ppath(v, year, "lgbm"))
        un = metrics(ppath(v, year, "hrrr"))
        if lg is None:
            print(f"{v:20s} {'--':>9s} | {'(no LightGBM parquet)':^22s} | "
                  f"{'':^22s} |"); continue
        note = "median" if v in QUANTILE_VARS else ""
        lgs = f"{lg['rmse']:7.3f} {lg['bias']:+7.3f} {lg['bf']:6.3f}"
        if un:
            uns = f"{un['rmse']:7.3f} {un['bias']:+7.3f} {un['bf']:6.3f}"
            ratio = lg["rmse"] / un["rmse"] if un["rmse"] > 0 else float("inf")
            flag = "OK" if 0.5 <= ratio <= 2.0 else f"CHECK x{ratio:.1f}"
        else:
            uns = f"{'(no U-Net)':^22s}"; flag = "no ref"
        extra = f"  [{note}]" if note else ""
        print(f"{v:20s} {lg['n']:>9,d} | {lgs} | {uns} | {flag}{extra}")
    print("=" * 92)
    print("bf = bias-free RMSE = sqrt(RMSE^2 - bias^2), the primary metric. "
          "flag CHECK = LightGBM RMSE is >2x or <0.5x the U-Net's (inspect that "
          "variable's train log). Quantile vars scored on the median [median].")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--year2", type=int, default=None, help="also score a second year")
    args = ap.parse_args()
    score_year(args.year)
    if args.year2:
        score_year(args.year2)


if __name__ == "__main__":
    main()
