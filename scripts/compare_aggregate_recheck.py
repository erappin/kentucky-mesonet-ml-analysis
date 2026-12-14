#!/usr/bin/env python3
"""compare_aggregate_recheck.py -- verdict tool for the wind/precip
aggregate re-check. Compares recomputed aggregate_summary CSVs against
the originals and reports, per variable-year-method-statistic:

  * max absolute delta,
  * whether any value changes AT THE MANUSCRIPT'S REPORTED PRECISION
    (default 4 decimal places, matching crossyear_comparison_s1.csv;
    override with --decimals).

Exit code 0 = no reported-precision changes (tables stand);
exit code 3 = at least one cell moves (verdict lists every one).

Usage:
  python scripts/compare_aggregate_recheck.py \
      --old-dir outputs --new-dir outputs/recheck_agg \
      --vars wind_u wind_v precip --years 2024 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl


def find_csv(root: Path, year: str, var: str) -> Path | None:
    pats = [f"aggregate_summary_{year}_s1_{var}.csv",
            f"**/aggregate_summary_{year}_s1_{var}.csv"]
    for pat in pats:
        hits = sorted(root.glob(pat))
        if hits:
            if len(hits) > 1:
                print(f"  note: {len(hits)} matches for {pat}; using {hits[0]}")
            return hits[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-dir", type=Path, required=True)
    ap.add_argument("--new-dir", type=Path, required=True)
    ap.add_argument("--vars", nargs="+", required=True)
    ap.add_argument("--years", nargs="+", required=True)
    ap.add_argument("--decimals", type=int, default=4,
                    help="reported precision (crossyear tables: 4)")
    a = ap.parse_args()

    any_reported_change = False
    grand_max = 0.0
    for year in a.years:
        for var in a.vars:
            old_p = find_csv(a.old_dir, year, var)
            new_p = find_csv(a.new_dir, year, var)
            if old_p is None or new_p is None:
                print(f"!! {year} {var}: missing "
                      f"(old={old_p}, new={new_p}) -- cannot judge")
                any_reported_change = True
                continue
            old = pl.read_csv(old_p)
            new = pl.read_csv(new_p)
            keys = [c for c in old.columns
                    if old.schema[c] == pl.Utf8]        # method/name cols
            nums = [c for c in old.columns
                    if c in new.columns and old.schema[c] != pl.Utf8]
            j = old.join(new, on=keys, how="inner", suffix="_new")
            if len(j) != len(old):
                print(f"!! {year} {var}: row mismatch "
                      f"({len(old)} old vs {len(j)} joined)")
                any_reported_change = True
            vmax = 0.0
            moved = []
            for c in nums:
                d = (j[c] - j[f"{c}_new"]).abs()
                if d.max() is None:
                    continue
                vmax = max(vmax, float(d.max()))
                r_old = j[c].round(a.decimals)
                r_new = j[f"{c}_new"].round(a.decimals)
                neq = (r_old != r_new)
                if neq.any():
                    for row in j.filter(neq).iter_rows(named=True):
                        moved.append((row.get(keys[0], "?"), c,
                                      row[c], row[f"{c}_new"]))
            grand_max = max(grand_max, vmax)
            tag = "OK (sub-rounding)" if not moved else "CHANGED"
            print(f"{year} {var:>8}: max |delta| = {vmax:.3e}  -> {tag}")
            for m, c, ov, nv in moved:
                any_reported_change = True
                print(f"    {m} / {c}: {ov} -> {nv}")

    print("\n================ VERDICT ================")
    print(f"grand max |delta| = {grand_max:.3e}")
    if any_reported_change:
        print("At least one cell CHANGES at reported precision (or a file "
              "was missing). The listed cells need updating in the "
              "manuscript tables; everything else stands.")
        return 3
    print("NO cell changes at reported precision: Tables stand untouched; "
          "the re-check becomes a ledger line.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
