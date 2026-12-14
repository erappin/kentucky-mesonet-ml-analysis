#!/usr/bin/env python
"""
check_time_overflow.py
======================

Scan prediction parquets for the ns-magnitude-under-a-us-label time corruption.

Symptom: the time column reads as year 55969 instead of 2024. The integers are
nanoseconds since the epoch but the parquet schema labels them microseconds, so
any reader that trusts the label lands ~54000 years in the future.

    2024 in ns  ~ 1.7e18      <- what is stored
    2024 in us  ~ 1.7e15      <- what the label claims
    1.7e18 us   = year ~55969 <- what you get

Recovery is exact: reinterpret the same integers as nanoseconds. No data is
lost, so this is a relabel, not an estimate.

Usage:
    # scan everything, change nothing
    python check_time_overflow.py --glob 'outputs/reports/preds_*.parquet'

    # scan and repair in place, keeping a .bak of each repaired file
    python check_time_overflow.py --glob 'outputs/reports/preds_*.parquet' --fix

    # repair into a separate directory instead of in place
    python check_time_overflow.py --glob 'outputs/reports/preds_*.parquet' \
        --fix --out-dir outputs/reports/time_fixed
"""

from __future__ import annotations

import argparse
import glob as globmod
import os
import shutil
import sys

import numpy as np
import pandas as pd

PLAUSIBLE = (pd.Timestamp("2000-01-01"), pd.Timestamp("2035-01-01"))


def fmt(ts):
    """Format a Timestamp that may fall outside Python's datetime range."""
    try:
        return str(ts.date())
    except Exception:
        return str(ts.to_numpy())[:10]


def classify(series):
    """Return (status, detail, repaired_series_or_None)."""
    if not pd.api.types.is_datetime64_any_dtype(series):
        return "not-datetime", f"dtype={series.dtype}", None

    s = series.dropna()
    if s.empty:
        return "empty", "no non-null values", None

    lo, hi = s.min(), s.max()
    if PLAUSIBLE[0] <= lo and hi <= PLAUSIBLE[1]:
        return "ok", f"{fmt(lo)} .. {fmt(hi)}", None

    # try reinterpreting the raw integers as nanoseconds
    raw = series.astype("int64")
    fixed = pd.to_datetime(raw, unit="ns", errors="coerce")
    f = fixed.dropna()
    if not f.empty and PLAUSIBLE[0] <= f.min() and f.max() <= PLAUSIBLE[1]:
        return ("ns-under-us",
                f"stored {fmt(lo)} .. {fmt(hi)}  ->  "
                f"recovered {fmt(f.min())} .. {fmt(f.max())}",
                fixed)

    return "unknown", f"{fmt(lo)} .. {fmt(hi)}; ns reinterpretation did not help", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="outputs/reports/preds_*.parquet")
    ap.add_argument("--time-col", default="time")
    ap.add_argument("--fix", action="store_true",
                    help="rewrite affected files with the corrected time column")
    ap.add_argument("--out-dir", default=None,
                    help="write repaired copies here instead of in place")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the .bak copy when repairing in place")
    args = ap.parse_args()

    paths = sorted(globmod.glob(args.glob))
    if not paths:
        sys.exit(f"no files matched {args.glob!r}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    counts = {}
    affected = []
    width = max(len(os.path.basename(p)) for p in paths)

    for path in paths:
        name = os.path.basename(path)
        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            print(f"{name:{width}s}  READ-FAIL   {exc}")
            counts["read-fail"] = counts.get("read-fail", 0) + 1
            continue

        if args.time_col not in df.columns:
            print(f"{name:{width}s}  NO-TIME-COL")
            counts["no-time-col"] = counts.get("no-time-col", 0) + 1
            continue

        status, detail, fixed = classify(df[args.time_col])
        counts[status] = counts.get(status, 0) + 1
        tag = {"ok": "OK        ", "ns-under-us": "CORRUPT   ",
               "unknown": "UNKNOWN   ", "empty": "EMPTY     ",
               "not-datetime": "NOT-DT    "}[status]
        print(f"{name:{width}s}  {tag}  {detail}")

        if status == "ns-under-us":
            affected.append(path)
            if args.fix:
                df[args.time_col] = fixed
                if args.out_dir:
                    dest = os.path.join(args.out_dir, name)
                else:
                    dest = path
                    if not args.no_backup:
                        shutil.copy2(path, path + ".bak")
                tmp = dest + ".tmp"
                df.to_parquet(tmp, index=False)
                os.replace(tmp, dest)
                print(f"{'':{width}s}  repaired -> {dest}")

    print()
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if affected and not args.fix:
        print(f"\n{len(affected)} file(s) carry the corruption. "
              f"Re-run with --fix to repair them.")
    elif affected and args.fix:
        print(f"\nrepaired {len(affected)} file(s).")


if __name__ == "__main__":
    main()
