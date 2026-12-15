#!/usr/bin/env python3
"""Read-only: which hours of the day each Paper A prediction file covers.

For air temperature in 2024 and 2025, and for the LightGBM ("lgbm"), U-Net
("hrrr") and stacked ("ensemble") files, prints the row count, station count,
how many of the 24 UTC hours appear, and the same for one station (FARM).
Run from the repo root:  python scripts/check_pred_hours.py
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
VAR = sys.argv[1] if len(sys.argv) > 1 else "air_temperature"
STATION = sys.argv[2] if len(sys.argv) > 2 else "FARM"


def normalize_time_ns(df):
    epoch = df.select(pl.col("time").cast(pl.Int64).alias("e"))["e"].drop_nulls()
    mx = abs(int(epoch.max())) if len(epoch) else 0
    scale = (1 if mx > 1e17 else 1_000 if mx > 1e14
             else 1_000_000 if mx > 1e11 else 1_000_000_000)
    return df.with_columns(
        (pl.col("time").cast(pl.Int64) * scale).cast(pl.Datetime("ns")).alias("time"))


def hours_of(df):
    t = df["time"].to_numpy().astype("datetime64[ns]")
    h = ((t - t.astype("datetime64[D]")) // np.timedelta64(1, "h")).astype(int)
    return np.bincount(h, minlength=24), t


for year in (2024, 2025):
    for tag in ("lgbm", "hrrr", "ensemble"):
        p = REPORTS / f"preds_{VAR}_{year}-01-01_{year + 1}-01-01_{tag}.parquet"
        if not p.exists():
            print(f"{year} {tag:9s} MISSING {p.name}")
            continue
        df = normalize_time_ns(pl.read_parquet(str(p), columns=["station_id", "time"]))
        df = df.with_columns(pl.col("station_id").cast(pl.Utf8))
        cnt, t = hours_of(df)
        st = df.filter(pl.col("station_id") == STATION)
        scnt = hours_of(st)[0] if st.height else np.zeros(24, int)
        print(f"{year} {tag:9s} rows {df.height:>9,}  stations {df['station_id'].n_unique():>3}  "
              f"UTC hours {int((cnt > 0).sum()):>2}/24  "
              f"{str(t.min())[:13]} to {str(t.max())[:13]}  |  {STATION}: rows {st.height:>6,}, "
              f"hours {int((scnt > 0).sum()):>2}/24")
        if (cnt > 0).sum() < 24 or 0 < (scnt > 0).sum() < 24:
            print("      rows by UTC hour, all stations:", cnt.tolist())
            print(f"      rows by UTC hour, {STATION}:     ", scnt.tolist())
