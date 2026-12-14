#!/usr/bin/env python
"""Read-only probe: report station variable names, value ranges, and counts.

Used to verify units (especially pressure: Pa vs hPa vs kPa) and check the
wind/solar variables before writing the multi-variable training batch.
Safe to run alongside a GPU training job -- it only scans the parquet.

Usage:  python scripts/probe_station_units.py
"""

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "stations.parquet"


def main():
    if not CACHE.exists():
        print(f"ERROR: {CACHE} not found.")
        return 1

    lf = pl.scan_parquet(str(CACHE))
    df = (lf.filter(pl.col("is_valid"))
            .group_by("variable")
            .agg(pl.col("value").min().alias("min"),
                 pl.col("value").max().alias("max"),
                 pl.col("value").mean().alias("mean"),
                 pl.col("value").std().alias("std"),
                 pl.len().alias("n"))
            .sort("variable")).collect()

    with pl.Config(tbl_rows=50, tbl_cols=10, float_precision=2):
        print(df)

    # quick unit hints for the variables that matter for the batch
    rows = {r["variable"]: r for r in df.to_dicts()}
    print("\n--- unit hints ---")
    if "P_sta" in rows:
        m = rows["P_sta"]["mean"]
        unit = ("hPa/mb" if 800 < m < 1100 else
                "kPa" if 80 < m < 110 else
                "Pa" if 80000 < m < 110000 else "UNKNOWN")
        print(f"P_sta mean={m:.1f} -> looks like {unit} "
              f"(HRRR sp is Pa ~101000; residual needs matching units)")
    if "RH" in rows:
        mx = rows["RH"]["max"]
        print(f"RH max={mx:.1f} -> {'0-100 scale' if mx > 1.5 else '0-1 scale'}")
    if "swdn" in rows:
        print(f"swdn min={rows['swdn']['min']:.1f} max={rows['swdn']['max']:.1f} "
              f"(expect 0 at night .. ~1000 W/m2 peak; zero-inflated)")
    for w in ("ws10", "wd10"):
        if w in rows:
            print(f"{w} min={rows[w]['min']:.1f} max={rows[w]['max']:.1f} "
                  f"{'(degrees, circular!)' if w == 'wd10' else '(speed m/s)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
