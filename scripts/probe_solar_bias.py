#!/usr/bin/env python
"""Diagnose the solar_radiation night-time +170 W/m2 bias.

Both base and HRRR models over-predict ~170 W/m2 during 00-06 and 06-12, i.e.
they predict substantial radiation when the truth is ~0. Hypotheses to test:

  H1 (normalization): solar is z-scored over a day/night-bimodal, zero-inflated
     distribution. "Predict the mean" (~174 W/m2) is a low-MSE strategy, and
     that mean IS the night over-prediction. Plain z-score can't represent the
     hard zero floor.
  H2 (no night signal): the model has no feature telling it the sun is down
     (cos_sza is a placeholder = 0 per the channel list), so it cannot know
     night from day except via diurnal sin/cos -> weak.
  H3 (data): station 'swdn' at night really is ~0 (rule out a units/offset bug
     in the target itself).

This probe checks the target distribution by hour-of-day and the normalization
family, and reports what a 'predict-the-mean' baseline bias would be at night.

Usage:  python scripts/probe_solar_bias.py
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache" / "stations.parquet"


def main():
    # H3 + H1: target distribution of swdn by hour of day
    lf = pl.scan_parquet(str(CACHE)).filter(
        (pl.col("variable") == "swdn") & (pl.col("is_valid"))
    ).select(["time", "value"])
    df = lf.collect()
    hod = df["time"].dt.hour()
    vals = df["value"].to_numpy()
    h = hod.to_numpy()

    print("[H3] swdn target by hour-of-day (UTC):")
    print("  hour   mean     p50    p95    frac==0")
    for hr in range(0, 24, 2):
        m = h == hr
        if m.sum() == 0:
            continue
        v = vals[m]
        frac0 = float((v < 1.0).mean())
        print(f"   {hr:02d}   {v.mean():7.1f} {np.median(v):6.1f} "
              f"{np.percentile(v,95):6.1f}   {frac0:.2f}")

    overall_mean = float(vals.mean())
    night_mask = (h < 11) | (h >= 23)   # rough UTC night for KY (~LST-5/6)
    night_truth = float(vals[night_mask].mean())
    print(f"\n[H1] overall mean swdn = {overall_mean:.1f} W/m2")
    print(f"     'predict the overall mean' at night would over-predict by "
          f"~{overall_mean - night_truth:.0f} W/m2 (observed bias was ~+170)")
    print(f"     night truth mean = {night_truth:.1f} (≈0 expected)")

    # H1: confirm normalization family for swdn
    from src.data.tile_dataset import _ZSCORE, _UNIT, _LOG1PZ
    fam = ("zscore" if "swdn" in _ZSCORE else
           "unit" if "swdn" in _UNIT else
           "log1pz" if "swdn" in _LOG1PZ else "UNDEFINED")
    print(f"\n[H1] swdn normalization family = {fam}")
    if fam == "zscore":
        print("     -> plain z-score over a bimodal/zero-inflated target. This is")
        print("        consistent with the mean-reversion night bias. A day-mask")
        print("        or clear-sky-ratio target would let the model express the")
        print("        hard zero floor. (cos_sza channel is a 0 placeholder, so")
        print("        the model has no strong 'sun is down' feature -> H2 also.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
