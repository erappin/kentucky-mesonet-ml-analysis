#!/usr/bin/env python
"""Seasonal bias correction for the base-model predictions.

WHY (and how this differs from METHODOLOGY 5.7 CQR):
  The full-year 2024 LOO eval showed the 3-year HRRR models carry a SEASONAL
  POINT BIAS the baseline lacks (e.g. air_temperature HRRR: DJF -0.31, JJA
  +0.58). That inflates HRRR's aggregate RMSE even though its bias-free RMSE and
  highland skill match or beat the baseline.

  METHODOLOGY 5.7 (Conformalized Quantile Regression) widens prediction INTERVALS
  for 90% coverage on the diffusion ensemble -- it calibrates uncertainty, NOT
  the point prediction. A symmetric interval widening does not remove a median
  bias. So CQR is the wrong tool for this problem (and operates on the not-yet-
  built diffusion ensemble). The right tool for a seasonal POINT bias is an
  additive per-season correction, which is what this module does. The two are
  complementary: bias-correct the point prediction here; CQR-calibrate the
  interval later, once diffusion exists.

METHOD (honest split, mirroring 5.7's "held-out portion of the calibration year"):
  * FIT on a calibration set: b_s = mean(y_pred - y_true) within season s.
  * APPLY to a (disjoint) test set: y_corr = y_pred - b_s.
  Reports RMSE / bias / bias-free-RMSE before and after, overall and per season.
  NEVER fit and evaluate on the same rows -- that would be optimistic. Two modes:
    --calib PARQUET --test PARQUET     : fit on calib, apply+score on test (the
                                         real 2024-calibrate / 2025-test split)
    --calib PARQUET --self-split        : split one file 50/50 by time for an
                                         honest in-year sanity check before 2025
                                         predictions exist.

Inputs are the parquet files written by evaluate_leave_station_out.py
--dump-predictions  (columns: station_id, y_true, y_pred, elev_m, time).

Usage:
  # honest in-year check on 2024 (no 2025 data yet):
  python scripts/bias_correct.py --calib outputs/reports/preds_air_temperature_2024-01-01_2025-01-01_hrrr.parquet --self-split
  # real calibrate-2024 / apply-2025 (once 2025 preds exist):
  python scripts/bias_correct.py \
      --calib outputs/reports/preds_air_temperature_2024-01-01_2025-01-01_hrrr.parquet \
      --test  outputs/reports/preds_air_temperature_2025-01-01_2026-01-01_hrrr.parquet
"""

import argparse
import math
import numpy as np
import polars as pl

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def add_season(df: pl.DataFrame) -> pl.DataFrame:
    months = df["time"].dt.month().to_list()
    return df.with_columns(pl.Series("season", [SEASON[m] for m in months]))


def metrics(y_true, y_pred):
    e = y_pred - y_true
    rmse = float(np.sqrt(np.mean(e * e)))
    bias = float(np.mean(e))
    biasfree = math.sqrt(max(rmse * rmse - bias * bias, 0.0))
    return rmse, bias, biasfree


def fit_season_bias(calib: pl.DataFrame) -> dict:
    """b_s = mean(pred - true) per season, on the calibration rows only."""
    g = (calib.with_columns((pl.col("y_pred") - pl.col("y_true")).alias("err"))
              .group_by("season").agg(pl.col("err").mean().alias("b")))
    return {row["season"]: float(row["b"]) for row in g.to_dicts()}


def apply_bias(df: pl.DataFrame, b: dict) -> np.ndarray:
    corr = np.array([b.get(s, 0.0) for s in df["season"].to_list()])
    return df["y_pred"].to_numpy() - corr


def report(tag, yt, yp):
    r, b, bf = metrics(yt, yp)
    print(f"  {tag:18s} RMSE={r:.4f}  bias={b:+.4f}  bias-free={bf:.4f}")
    return r, b, bf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, help="calibration predictions parquet")
    ap.add_argument("--test", default=None, help="test predictions parquet (disjoint)")
    ap.add_argument("--self-split", action="store_true",
                    help="no separate test file: split --calib 50/50 by time for "
                         "an honest in-year check")
    args = ap.parse_args()

    calib_all = add_season(pl.read_parquet(args.calib))

    if args.self_split:
        # Split WITHIN each season (alternate rows by time order) so both halves
        # contain all four seasons -- a plain median-time split can put whole
        # seasons on one side and defeat the per-season fit. Fit and eval rows
        # remain disjoint.
        calib_all = calib_all.with_columns(
            pl.col("time").rank("ordinal").over("season").alias("_rk"))
        calib = calib_all.filter(pl.col("_rk") % 2 == 0).drop("_rk")
        test = calib_all.filter(pl.col("_rk") % 2 == 1).drop("_rk")
        print(f"SELF-SPLIT honest check (season-stratified): fit n={len(calib)}, "
              f"apply n={len(test)}; both halves cover all seasons.")
    elif args.test:
        calib = calib_all
        test = add_season(pl.read_parquet(args.test))
        print(f"CALIBRATE/APPLY: fit on calib (n={len(calib)}), apply to test (n={len(test)}).")
    else:
        ap.error("provide either --test PARQUET or --self-split")

    b = fit_season_bias(calib)
    print("\nfitted per-season bias (pred-true), from calibration set:")
    for s in ["DJF", "MAM", "JJA", "SON"]:
        if s in b:
            print(f"  {s}: {b[s]:+.4f}")

    yt = test["y_true"].to_numpy()
    yp_raw = test["y_pred"].to_numpy()
    yp_cor = apply_bias(test, b)

    print("\non the held-out/test set:")
    r0, b0, bf0 = report("before correction", yt, yp_raw)
    r1, b1, bf1 = report("after correction", yt, yp_cor)
    print(f"\n  -> RMSE {r0:.4f} -> {r1:.4f}  ({100*(r1-r0)/r0:+.1f}%);  "
          f"|bias| {abs(b0):.4f} -> {abs(b1):.4f}")
    if r1 < r0 - 1e-9:
        print("  -> seasonal bias correction REDUCES RMSE on held-out data: the bias "
              "was real and removable (not overfit to the calibration split).")
    else:
        print("  -> no RMSE reduction on held-out data: the bias was not a stable "
              "seasonal offset (do not apply).")

    # per-season after-correction bias (should be ~0 if the offset was stable)
    test2 = test.with_columns(pl.Series("yp_cor", yp_cor))
    print("\n  per-season bias AFTER correction (should be near 0 if stable):")
    for s in ["DJF", "MAM", "JJA", "SON"]:
        sub = test2.filter(pl.col("season") == s)
        if len(sub):
            e = sub["yp_cor"].to_numpy() - sub["y_true"].to_numpy()
            print(f"    {s}: {float(np.mean(e)):+.4f}  (n={len(sub)})")


if __name__ == "__main__":
    main()
