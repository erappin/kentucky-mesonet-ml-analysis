#!/usr/bin/env python
"""
build_station_cache.py
======================

Standalone driver for the existing MesonetLoader. Reads the Kentucky
Mesonet station CSVs in KYmesDATAnew/, runs the full QC + resample
pipeline, and writes the long-format station cache parquet that
NeighborIndex / snapshot() / the tile builder all consume.

This deliberately does NOT depend on config/config.yaml path
interpolation (which still points at the Mac). Paths are derived from
this file's location.

Usage:
    # quick validation on a single year
    python scripts/build_station_cache.py 2021

    # full training+val+test span
    python scripts/build_station_cache.py 2021 2022 2023 2024 2025
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make `src` importable when run from anywhere.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.mesonet_loader import MesonetLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("build_station_cache")

DATA_DIR = ROOT / "KYmesDATAnew"
OUT_PATH = ROOT / "data" / "cache" / "stations.parquet"
DT_MINUTES = 60  # analysis cadence; matches config.grid.dt_minutes


def main(argv: list[str]) -> int:
    years = [int(y) for y in argv] if argv else [2021]
    log.info("Data dir : %s", DATA_DIR)
    log.info("Out path : %s", OUT_PATH)
    log.info("Years    : %s", years)
    log.info("Cadence  : %d min", DT_MINUTES)

    if not DATA_DIR.exists():
        log.error("Data dir does not exist: %s", DATA_DIR)
        return 1

    n_csv = len(list(DATA_DIR.glob("*.csv")))
    log.info("Found %d CSV files (metadata sidecars are skipped automatically).", n_csv)

    loader = MesonetLoader(data_dir=DATA_DIR, qc_cfg=None)

    # Sanity-check metadata resolves before the long ingest.
    meta = loader.load_metadata()
    log.info("Metadata: %d stations with lat/lon/elev.", len(meta))
    if len(meta) == 0:
        log.warning("No metadata resolved — spatial buddy check will be skipped.")

    out = loader.build_cache(
        years=years,
        out_path=OUT_PATH,
        dt_minutes=DT_MINUTES,
    )
    log.info("DONE. Cache written to %s", out)

    # Quick read-back so the run ends with a concrete confirmation.
    import polars as pl
    df = pl.read_parquet(out)
    log.info("Cache rows        : %d", len(df))
    log.info("Distinct stations : %d", df["station_id"].n_unique())
    log.info("Variables present : %s", sorted(df["variable"].unique().to_list()))
    log.info("Time range        : %s .. %s",
             df["time"].min(), df["time"].max())
    valid_frac = df["is_valid"].mean()
    log.info("Valid fraction    : %.3f", valid_frac if valid_frac is not None else float("nan"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
