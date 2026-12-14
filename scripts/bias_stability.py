#!/usr/bin/env python
"""2024-vs-2025 bias-stability comparison.

The cross-year calibration (fit-2024 / apply-2025) recovered dew_point cleanly
(-6.2%) but barely moved air_temperature (-0.0%) and only partly helped
station_pressure (-3.0%). The additive correction assumes the per-season bias is
the SAME in 2024 and 2025. This reads both years' prediction parquets and lays
the per-season raw bias side by side to test that assumption directly, so the
treatment of each variable is decided on evidence:

  * If 2024 and 2025 per-season biases MATCH -> additive 2024->2025 correction
    is valid (dew_point should look like this).
  * If they differ by a roughly CONSTANT shift across seasons -> the seasonal
    SHAPE is stable but the annual mean drifted; a fixed additive correction
    under/over-shoots by that constant, but a smooth/updated offset could work.
  * If the seasonal SHAPE changed (ranking or spread differs) -> the bias is
    non-stationary; an additive correction is the wrong model. Report bias-free.

Diagnostics printed per variable:
  - per-season bias for 2024 and 2025, and their difference (2025-2024)
  - SHIFT = mean of the per-season differences (the annual-mean drift)
  - SHAPE RESIDUAL = std of (difference - SHIFT) = how much the per-season
    pattern changed beyond a constant shift. Small -> shape stable.
  - the seasonal SPREAD (max-min bias) in each year.

No new compute; pure read of the existing preds_*.parquet.

Usage:
  python scripts/bias_stability.py                       # default 3 calibratables, hrrr
  python scripts/bias_stability.py --vars air_temperature --model hrrr
  python scripts/bias_stability.py --vars dew_point station_pressure air_temperature
"""

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    import polars as pl
except ImportError as ex:
    sys.stderr.write(f"ERROR: needs numpy+polars ({ex}). Run: conda activate "
                     "mesonet-interp\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
ORDER = ["DJF", "MAM", "JJA", "SON"]


def preds(v, year, model):
    s, e = f"{year}-01-01", f"{year+1}-01-01"
    return REPORT_DIR / f"preds_{v}_{s}_{e}_{model}.parquet"


def season_bias(path):
    """per-season mean(pred-true) and overall, from a preds parquet."""
    df = pl.read_parquet(str(path), columns=["y_true", "y_pred", "time"])
    months = df["time"].dt.month().to_list()
    seas = [SEASON[m] for m in months]
    df = df.with_columns(pl.Series("season", seas),
                         (pl.col("y_pred") - pl.col("y_true")).alias("err"))
    g = df.group_by("season").agg(pl.col("err").mean().alias("b"))
    by = {r["season"]: float(r["b"]) for r in g.to_dicts()}
    overall = float(df["err"].mean())
    return by, overall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vars", nargs="*",
                    default=["dew_point", "station_pressure", "air_temperature"])
    ap.add_argument("--model", default="hrrr")
    args = ap.parse_args()

    print(f"\n2024-vs-2025 BIAS STABILITY  (model={args.model})")
    print("=" * 70)
    print("Tests whether the per-season bias is stable enough for an additive "
          "2024->2025 correction.\n")

    for v in args.vars:
        p24, p25 = preds(v, 2024, args.model), preds(v, 2025, args.model)
        if not p24.exists() or not p25.exists():
            print(f"### {v}: missing parquet "
                  f"({'2024 ok' if p24.exists() else '2024 MISSING'}, "
                  f"{'2025 ok' if p25.exists() else '2025 MISSING'}) -- skipped\n")
            continue
        by24, ov24 = season_bias(p24)
        by25, ov25 = season_bias(p25)
        diffs = [by25[s] - by24[s] for s in ORDER]
        shift = float(np.mean(diffs))
        shape_resid = float(np.std([d - shift for d in diffs]))
        spread24 = max(by24.values()) - min(by24.values())
        spread25 = max(by25.values()) - min(by25.values())

        print(f"### {v}")
        print(f"  {'season':8s} {'2024':>9s} {'2025':>9s} {'2025-2024':>10s}")
        for s in ORDER:
            print(f"  {s:8s} {by24[s]:+9.3f} {by25[s]:+9.3f} {by25[s]-by24[s]:+10.3f}")
        print(f"  {'overall':8s} {ov24:+9.3f} {ov25:+9.3f} {ov25-ov24:+10.3f}")
        print(f"  seasonal spread (max-min):  2024 {spread24:.3f}   2025 {spread25:.3f}")
        print(f"  annual-mean SHIFT (2025-2024): {shift:+.3f}")
        print(f"  SHAPE RESIDUAL (std of per-season diff minus shift): {shape_resid:.3f}")

        # verdict: thresholds scale with the variable's own bias magnitude
        scale = max(abs(ov24), abs(ov25), 1e-6)
        shift_frac = abs(shift) / scale
        if shape_resid < 0.03 and abs(shift) < 0.03:
            verdict = ("STABLE -> additive 2024->2025 correction is valid "
                       "(matches both shape and level).")
        elif shape_resid < 0.03:
            verdict = (f"SHAPE STABLE but LEVEL DRIFTED by {shift:+.3f}: a fixed 2024 "
                       "offset under/over-shoots; an updated or smooth offset could "
                       "work, but a single additive 2024->2025 number leaves ~"
                       f"{abs(shift):.3f} residual.")
        else:
            verdict = (f"SHAPE CHANGED (residual {shape_resid:.3f}): the seasonal "
                       "pattern is non-stationary year-over-year -> additive "
                       "correction is the wrong model; report bias-free RMSE.")
        print(f"  -> {verdict}\n")

    print("Reading guide: dew_point is expected STABLE; air_temperature is the one "
          "to scrutinize. SHAPE RESIDUAL is the deciding number -- if it is small, "
          "the failure was only a level drift (fixable); if large, the additive "
          "model itself does not hold across years.")


if __name__ == "__main__":
    main()
