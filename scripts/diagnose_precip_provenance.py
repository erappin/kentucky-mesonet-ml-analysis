#!/usr/bin/env python3
"""diagnose_precip_provenance.py -- quantify the precip resampling defect
WITHOUT rebuilding anything.

Defect (mesonet_loader.resample_to_cadence line ~507): hourly precip is
``pl.col("precip_5min").sum()`` with no coverage guard. Polars sum over
an all-null group returns 0, so gauge-silent hours become valid 0.0 mm
(fabricated zeros); partially covered hours sum only the available
slots (undercounted accumulations).

This script reads the RAW per-station CSVs, computes per-hour precip
slot coverage independently of the loader, joins against the hourly
cache, and reports per station and in total:

  fabricated : cache says valid precip, raw coverage is 0/12
  undercover : cache valid, raw coverage 1-7 of 12 (< 8/12 threshold)
  undercount>0 : undercover hours whose reported sum is positive
                 (real rain undercounted -- the verification-relevant set)

Read-only. Run:  python scripts/diagnose_precip_provenance.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "KYmesDATA_2020_2025"
CACHE = REPO / "data" / "cache" / "stations.parquet"

PRECIP_CANDS = ("PRCP", "PREC", "Rainfall", "Precip5", "precip_5min")
TIME_CANDS = ("timestamp_utc", "TIMESTAMP", "timestamp", "UTCTimestamp",
              "datetime", "Date_Time", "time")
SLOTS = 12


def find_col(cols, cands):
    low = {c.lower().split(" [")[0].strip().lstrip("\ufeff"): c for c in cols}
    for cand in cands:
        if cand.lower() in low:
            return low[cand.lower()]
    for c in cols:                       # substring fallback
        base = c.lower()
        if any(k.lower() in base for k in cands):
            return c
    return None


def main() -> None:
    cache = (pl.scan_parquet(CACHE)
             .filter(pl.col("variable") == "precip")
             .select(["station_id", "time", "value", "is_valid"])
             .collect())
    cache = cache.with_columns(
        pl.col("time").dt.convert_time_zone("UTC").dt.replace_time_zone(None)
          .alias("hour"))
    print(f"cache precip rows: {len(cache)}, "
          f"valid: {cache['is_valid'].sum()}")

    rows = []
    csvs = sorted(RAW_DIR.glob("*.csv"))
    for k, p in enumerate(csvs, 1):
        sid = p.stem
        try:
            df = pl.read_csv(p, infer_schema_length=5000,
                             ignore_errors=True)
        except Exception as e:
            print(f"  !! {sid}: read failed ({e})")
            continue
        tcol = find_col(df.columns, TIME_CANDS)
        pcol = find_col(df.columns, PRECIP_CANDS)
        if tcol is None or pcol is None:
            print(f"  !! {sid}: columns not found "
                  f"(time={tcol}, precip={pcol}); "
                  f"cols={df.columns[:8]}")
            continue
        sub = (df.select([pl.col(tcol).alias("t"), pl.col(pcol).alias("p")])
                 .with_columns(
                     pl.col("t").str.to_datetime(strict=False, time_unit="us")
                     if df.schema[tcol] == pl.Utf8 else pl.col("t"),
                     pl.col("p").cast(pl.Float64, strict=False))
                 .drop_nulls("t"))
        sub = sub.with_columns(pl.col("t").dt.truncate("1h").alias("hour"))
        cov = (sub.group_by("hour")
                  .agg(n_valid=pl.col("p").is_not_null().sum(),
                       raw_sum=pl.col("p").sum())
                  .with_columns(pl.lit(sid).alias("station_id")))
        rows.append(cov)
        if k % 20 == 0:
            print(f"  scanned {k}/{len(csvs)} stations")
    raw = pl.concat(rows)
    print(f"raw hourly coverage rows: {len(raw)}")

    j = cache.join(raw, on=["station_id", "hour"], how="left")
    j = j.with_columns(pl.col("n_valid").fill_null(0))

    valid = j.filter(pl.col("is_valid"))
    fab = valid.filter(pl.col("n_valid") == 0)
    under = valid.filter((pl.col("n_valid") > 0)
                         & (pl.col("n_valid") < 8))
    under_wet = under.filter(pl.col("value") > 0)

    print("\n================ VERDICT ================")
    print(f"valid precip hours in cache : {len(valid):>10,}")
    print(f"fabricated zeros (0/12 raw) : {len(fab):>10,}"
          f"  ({100*len(fab)/max(len(valid),1):.2f}%)")
    print(f"under-covered (<8/12)       : {len(under):>10,}"
          f"  ({100*len(under)/max(len(valid),1):.2f}%)")
    print(f"  ...of which wet (sum > 0) : {len(under_wet):>10,}")
    if len(fab):
        top = (fab.group_by("station_id").agg(n=pl.len())
                  .sort("n", descending=True).head(10))
        print("\nfabricated zeros, top stations:")
        for r in top.iter_rows(named=True):
            print(f"  {r['station_id']:>6}  {r['n']:>8,}")
    # sanity: fabricated hours should all report value == 0 in the cache
    if len(fab):
        nz = fab.filter(pl.col("value") != 0)
        print(f"\nfabricated hours with nonzero cache value: {len(nz)} "
              "(expect 0; nonzero would falsify the mechanism)")

    out = REPO / "data" / "processed" / "precip_provenance_diag.csv"
    j.select(["station_id", "hour", "value", "is_valid",
              "n_valid", "raw_sum"]).write_csv(out)
    print(f"\nfull join written to {out}")


if __name__ == "__main__":
    main()
