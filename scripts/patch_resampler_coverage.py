#!/usr/bin/env python3
"""patch_resampler_coverage.py -- close the precip provenance hole in
resample_to_cadence (src/data/mesonet_loader.py).

Defects fixed:
  1. precip: ``sum()`` over all-null slots returns 0 -> fabricated
     valid dry hours; partial coverage sums only available slots ->
     undercounted accumulations. Fix: precip gains a valid_frac and is
     nulled below the SAME min_valid_frac threshold the mean variables
     use (8/12 by default).
  2. gust and wind (u, v): no coverage threshold at all (one valid
     5-min slot made a "valid" hour). Fix: same valid_frac + threshold.

No scaling/estimation is introduced: a retained precip hour is still
the plain sum over its available slots (>= 8 of 12), documented as an
accumulation over available reports. If you prefer the stricter
"all 12 slots or null" rule for precip, change PRECIP_STRICT to True
before running.

Idempotent, .bak-backed, compile-checked. Run from repo root:
    python scripts/patch_resampler_coverage.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PRECIP_STRICT = False   # True -> precip requires full 12/12 coverage

REPO = Path(__file__).resolve().parent
for cand in [REPO, REPO.parent, Path.cwd()]:
    if (cand / "src").is_dir():
        REPO = cand
        break
LOADER = REPO / "src" / "data" / "mesonet_loader.py"
MARK = "precip_5min_valid_frac"


def fail(msg):
    print(f"PATCH FAILED: {msg}")
    sys.exit(1)


def main() -> None:
    s = LOADER.read_text()
    if MARK in s:
        print("mesonet_loader.py: already patched, skipping")
        return

    # ---- 1. add valid_frac aggregations for gust and precip ----
    old1 = '''    if "wind_gust_5min" in df.columns:
        agg.append(pl.col("wind_gust_5min").max().alias("wind_gust_5min"))
    if "precip_5min" in df.columns:
        agg.append(pl.col("precip_5min").sum().alias("precip_5min"))'''
    if old1 not in s:
        fail("aggregation anchor not found")
    new1 = '''    if "_u" in df.columns:
        agg.append(pl.col("_u").is_not_null().mean().alias("_uv_valid_frac"))
    if "wind_gust_5min" in df.columns:
        agg.append(pl.col("wind_gust_5min").max().alias("wind_gust_5min"))
        agg.append(pl.col("wind_gust_5min").is_not_null().mean()
                   .alias("wind_gust_5min_valid_frac"))
    if "precip_5min" in df.columns:
        # NOTE: sum() over all-null slots returns 0 (polars), which
        # fabricates valid dry hours; the valid_frac below guards it.
        agg.append(pl.col("precip_5min").sum().alias("precip_5min"))
        agg.append(pl.col("precip_5min").is_not_null().mean()
                   .alias("precip_5min_valid_frac"))'''
    s = s.replace(old1, new1, 1)

    # ---- 2. extend the coverage-threshold pass ----
    old2 = '''    # Null out aggregates that don't meet the coverage threshold
    for var in ("air_temperature", "dew_point", "relative_humidity",
                "station_pressure", "solar_radiation"):
        col_vf = f"{var}_valid_frac"
        if col_vf in out.columns:
            out = out.with_columns(
                pl.when(pl.col(col_vf) >= min_valid_frac)
                  .then(pl.col(var)).otherwise(None).alias(var)
            ).drop(col_vf)'''
    if old2 not in s:
        fail("threshold anchor not found")
    strict = "1.0" if PRECIP_STRICT else "min_valid_frac"
    new2 = f'''    # Null out aggregates that don't meet the coverage threshold.
    # precip/gust/wind included: sum and max over sparse or empty slot
    # sets must not masquerade as fully observed hours (precip sum over
    # ZERO slots even fabricates a 0.0; see 2026-08 provenance audit).
    for var in ("air_temperature", "dew_point", "relative_humidity",
                "station_pressure", "solar_radiation",
                "wind_gust_5min", "precip_5min"):
        col_vf = f"{{var}}_valid_frac"
        if col_vf in out.columns:
            thresh = {strict} if var == "precip_5min" else min_valid_frac
            out = out.with_columns(
                pl.when(pl.col(col_vf) >= thresh)
                  .then(pl.col(var)).otherwise(None).alias(var)
            ).drop(col_vf)
    if "_uv_valid_frac" in out.columns:
        for var in ("wind_speed_10m", "wind_direction_10m"):
            if var in out.columns:
                out = out.with_columns(
                    pl.when(pl.col("_uv_valid_frac") >= min_valid_frac)
                      .then(pl.col(var)).otherwise(None).alias(var))
        out = out.drop("_uv_valid_frac")'''
    s = s.replace(old2, new2, 1)

    shutil.copy(LOADER, LOADER.with_suffix(".py.precip.bak"))
    LOADER.write_text(s)
    import py_compile
    py_compile.compile(str(LOADER), doraise=True)
    print("mesonet_loader.py: coverage guards added for precip, gust, "
          f"wind (precip strict={PRECIP_STRICT}); compiles")


if __name__ == "__main__":
    main()
