#!/usr/bin/env python
"""
audit_ny_dataset.py

Read-only audit of the processed New York State Mesonet product. Emits the
quantities that Part C section 2 is blocked on:

  * station count in the product and in the metadata
  * first and last valid timestamp
  * per-variable coverage, overall and by year
  * station elevation min / max / quartiles
  * mean and median nearest-neighbour station separation, computed in the
    HRRR Lambert conformal projection, for New York and (if available)
    Kentucky, so the density claim rests on a measurement rather than an
    assertion

Writes nothing to the input directories. All outputs go to --out-dir.

Usage
-----
    python audit_ny_dataset.py \
        --ny-parquet /home/pythoneric/NYprop/data/processed/stations_ny.parquet \
        --ny-meta    /home/pythoneric/NYprop/data/processed/stations_ny_meta.csv \
        --out-dir    /home/pythoneric/NYprop/data/processed/audit

Kentucky comparison is optional and skipped with a warning if the metadata
file is not found:

        --ky-meta /home/pythoneric/mesonet_interpolation/data/KYMN_Fall2025_Sites.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

# HRRR Lambert conformal conic, matching src/utils/grid.py HRRR_LCC_CRS.
HRRR_LCC_PROJ4 = (
    "+proj=lcc +lat_0=38.5 +lon_0=-97.5 "
    "+lat_1=38.5 +lat_2=38.5 +R=6371229 +units=m +no_defs"
)

STATION_CANDIDATES = ["station", "station_id", "stid", "site", "site_id"]
TIME_CANDIDATES = ["time", "timestamp", "timestamp_utc", "valid_time", "datetime"]
LAT_CANDIDATES = ["latitude", "lat", "lat_deg"]
LON_CANDIDATES = ["longitude", "lon", "long", "lon_deg"]
ELEV_CANDIDATES = ["elevation_m", "elevation", "elev_m", "elev", "altitude_m"]


def pick(cols, candidates, what):
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    raise SystemExit(
        f"ERROR: could not identify the {what} column. Looked for "
        f"{candidates}; file has {list(cols)}"
    )


def maybe_pick(cols, candidates):
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def schema_of(lf: pl.LazyFrame) -> dict:
    try:
        return dict(lf.collect_schema())
    except Exception:
        return dict(lf.schema)


def atomic_write_csv(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_csv(tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
#  Geometry                                                                    #
# --------------------------------------------------------------------------- #
def nearest_neighbour_stats(lat, lon, label):
    """Mean / median / quartile nearest-neighbour separation in km."""
    import pyproj
    from scipy.spatial import cKDTree

    ok = np.isfinite(lat) & np.isfinite(lon)
    n_drop = int((~ok).sum())
    lat, lon = np.asarray(lat)[ok], np.asarray(lon)[ok]
    if lat.size < 2:
        print(f"  {label}: fewer than two stations with coordinates, skipping")
        return None

    tx = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4326), pyproj.CRS.from_proj4(HRRR_LCC_PROJ4), always_xy=True
    )
    x, y = tx.transform(lon, lat)
    xy = np.column_stack([x, y])

    # k=2 because the first neighbour of each point is itself.
    dist, _ = cKDTree(xy).query(xy, k=2)
    nn_km = dist[:, 1] / 1000.0

    out = dict(
        network=label,
        n_stations_with_coords=int(lat.size),
        n_stations_missing_coords=n_drop,
        nn_mean_km=float(np.mean(nn_km)),
        nn_median_km=float(np.median(nn_km)),
        nn_p25_km=float(np.percentile(nn_km, 25)),
        nn_p75_km=float(np.percentile(nn_km, 75)),
        nn_min_km=float(np.min(nn_km)),
        nn_max_km=float(np.max(nn_km)),
        nn_mean_mi=float(np.mean(nn_km) / 1.609344),
        nn_median_mi=float(np.median(nn_km) / 1.609344),
    )
    print(
        f"  {label}: n={out['n_stations_with_coords']} "
        f"(missing coords {n_drop})  "
        f"NN mean {out['nn_mean_km']:.2f} km ({out['nn_mean_mi']:.2f} mi), "
        f"median {out['nn_median_km']:.2f} km ({out['nn_median_mi']:.2f} mi)"
    )
    return out


# --------------------------------------------------------------------------- #
#  Metadata audit                                                              #
# --------------------------------------------------------------------------- #
def audit_meta(path: Path, label: str):
    df = pl.read_csv(path, infer_schema_length=10000)
    cols = df.columns
    scol = pick(cols, STATION_CANDIDATES, "station")
    latc = maybe_pick(cols, LAT_CANDIDATES)
    lonc = maybe_pick(cols, LON_CANDIDATES)
    elvc = maybe_pick(cols, ELEV_CANDIDATES)

    print(f"\n[{label} metadata] {path}")
    print(f"  rows: {df.height}   unique stations: {df[scol].n_unique()}")
    if latc is None or lonc is None:
        print("  WARNING: no latitude/longitude columns found, spacing skipped")
        return df, scol, None, None

    lat = df[latc].cast(pl.Float64, strict=False).to_numpy()
    lon = df[lonc].cast(pl.Float64, strict=False).to_numpy()
    n_missing = int(np.sum(~(np.isfinite(lat) & np.isfinite(lon))))
    if n_missing:
        print(
            f"  WARNING: {n_missing} of {df.height} stations have missing "
            f"coordinates. This is the documented meta-assembly failure mode; "
            f"rerun the formatter without --limit before trusting the spacing."
        )

    elev_summary = None
    if elvc is not None:
        e = df[elvc].cast(pl.Float64, strict=False).to_numpy()
        e = e[np.isfinite(e)]
        if e.size:
            elev_summary = dict(
                network=label,
                n_with_elev=int(e.size),
                elev_min_m=float(e.min()),
                elev_p25_m=float(np.percentile(e, 25)),
                elev_median_m=float(np.median(e)),
                elev_p75_m=float(np.percentile(e, 75)),
                elev_max_m=float(e.max()),
            )
            print(
                f"  elevation (m): min {e.min():.1f}  p25 {np.percentile(e,25):.1f}  "
                f"median {np.median(e):.1f}  p75 {np.percentile(e,75):.1f}  "
                f"max {e.max():.1f}"
            )
            print(
                "  NOTE: this is the maximum STATION elevation. The maximum "
                "TERRAIN elevation in the domain is a separate number and must "
                "be read from the static layer once the NY grid exists."
            )
    return df, scol, (lat, lon), elev_summary


# --------------------------------------------------------------------------- #
#  Product audit                                                               #
# --------------------------------------------------------------------------- #
def audit_product(path: Path, out_dir: Path):
    lf = pl.scan_parquet(path)
    sch = schema_of(lf)
    cols = list(sch.keys())

    scol = pick(cols, STATION_CANDIDATES, "station")
    tcol = pick(cols, TIME_CANDIDATES, "time")

    is_long = ("variable" in [c.lower() for c in cols]) and (
        "value" in [c.lower() for c in cols]
    )
    layout = "long" if is_long else "wide"
    print(f"\n[product] {path}")
    print(f"  layout: {layout}   station col: {scol!r}   time col: {tcol!r}")
    print(f"  columns ({len(cols)}): {cols}")

    n_rows = lf.select(pl.len()).collect().item()
    n_sta = lf.select(pl.col(scol).n_unique()).collect().item()
    tmin, tmax = (
        lf.select(pl.col(tcol).min().alias("lo"), pl.col(tcol).max().alias("hi"))
        .collect()
        .row(0)
    )
    print(f"  rows: {n_rows:,}   unique stations: {n_sta}")
    print(f"  time span: {tmin}  ..  {tmax}")

    year = pl.col(tcol).dt.year().alias("year")

    if is_long:
        vcol = [c for c in cols if c.lower() == "variable"][0]
        valcol = [c for c in cols if c.lower() == "value"][0]
        validcol = maybe_pick(cols, ["is_valid", "valid", "qc_ok"])
        valid_expr = (
            (pl.col(valcol).is_not_null() & pl.col(validcol))
            if validcol
            else pl.col(valcol).is_not_null()
        )
        cov = (
            lf.with_columns(year)
            .group_by([vcol, "year"])
            .agg(
                pl.len().alias("n_slots"),
                valid_expr.sum().alias("n_valid"),
                pl.col(scol).n_unique().alias("n_stations"),
            )
            .with_columns(
                (pl.col("n_valid") / pl.col("n_slots")).alias("coverage_frac")
            )
            .sort([vcol, "year"])
            .collect()
        )
    else:
        skip = {scol.lower(), tcol.lower()}
        varcols = [
            c
            for c, dt in sch.items()
            if c.lower() not in skip and dt in (pl.Float32, pl.Float64, pl.Int32, pl.Int64)
        ]
        print(f"  variable columns ({len(varcols)}): {varcols}")
        frames = []
        for v in varcols:
            frames.append(
                lf.with_columns(year)
                .group_by("year")
                .agg(
                    pl.len().alias("n_slots"),
                    pl.col(v).is_not_null().sum().alias("n_valid"),
                    pl.col(scol).n_unique().alias("n_stations"),
                )
                .with_columns(pl.lit(v).alias("variable"))
            )
        cov = (
            pl.concat(frames)
            .with_columns((pl.col("n_valid") / pl.col("n_slots")).alias("coverage_frac"))
            .select(["variable", "year", "n_stations", "n_slots", "n_valid", "coverage_frac"])
            .sort(["variable", "year"])
            .collect()
        )

    atomic_write_csv(cov, out_dir / "ny_coverage_by_variable_year.csv")

    overall = (
        cov.group_by("variable")
        .agg(
            pl.col("n_slots").sum().alias("n_slots"),
            pl.col("n_valid").sum().alias("n_valid"),
        )
        .with_columns((pl.col("n_valid") / pl.col("n_slots")).alias("coverage_frac"))
        .sort("coverage_frac")
    )
    atomic_write_csv(overall, out_dir / "ny_coverage_overall.csv")

    print("\n  overall coverage by variable (ascending):")
    for r in overall.iter_rows(named=True):
        print(f"    {r['variable']:<24s} {r['coverage_frac']*100:6.2f}%  "
              f"({r['n_valid']:,} / {r['n_slots']:,})")

    return dict(
        layout=layout, n_rows=n_rows, n_stations=n_sta, t_min=str(tmin), t_max=str(tmax)
    )


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ny-parquet",
        default="/home/pythoneric/NYprop/data/processed/stations_ny.parquet",
    )
    ap.add_argument(
        "--ny-meta",
        default="/home/pythoneric/NYprop/data/processed/stations_ny_meta.csv",
    )
    ap.add_argument("--ky-meta", default=None,
                    help="Kentucky station metadata CSV for the spacing comparison")
    ap.add_argument(
        "--out-dir", default="/home/pythoneric/NYprop/data/processed/audit"
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ny_parquet = Path(args.ny_parquet)
    ny_meta = Path(args.ny_meta)
    for p in (ny_parquet, ny_meta):
        if not p.exists():
            raise SystemExit(f"ERROR: not found: {p}")

    print("=" * 78)
    print("NY MESONET PRODUCT AUDIT")
    print("=" * 78)

    prod = audit_product(ny_parquet, out_dir)
    ny_df, ny_scol, ny_coords, ny_elev = audit_meta(ny_meta, "NY")

    if prod["n_stations"] != ny_df[ny_scol].n_unique():
        print(
            f"\n  WARNING: station count differs between product "
            f"({prod['n_stations']}) and metadata "
            f"({ny_df[ny_scol].n_unique()}). Resolve before quoting either."
        )

    print("\n[nearest-neighbour station separation, HRRR LCC projection]")
    rows = []
    if ny_coords is not None:
        r = nearest_neighbour_stats(*ny_coords, "NY")
        if r:
            rows.append(r)

    if args.ky_meta:
        ky_path = Path(args.ky_meta)
        if not ky_path.exists():
            print(f"  WARNING: Kentucky metadata not found at {ky_path}, "
                  f"comparison skipped")
        else:
            ky_df, ky_scol, ky_coords, ky_elev = audit_meta(ky_path, "KY")
            if ky_coords is not None:
                r = nearest_neighbour_stats(*ky_coords, "KY")
                if r:
                    rows.append(r)
            if ky_elev:
                ny_elev = ny_elev or {}
    else:
        print("  Kentucky comparison skipped (pass --ky-meta to enable). "
              "The density claim in section 1 stays unsupported until this runs.")

    if rows:
        atomic_write_csv(pl.DataFrame(rows), out_dir / "station_spacing.csv")
        if len(rows) == 2:
            ny_m, ky_m = rows[0]["nn_mean_km"], rows[1]["nn_mean_km"]
            print(
                f"\n  DENSITY: NY mean NN {ny_m:.2f} km vs KY {ky_m:.2f} km. "
                f"NY is {100*(1 - ny_m/ky_m):+.1f}% in linear spacing."
            )
            print(
                "  If that margin is small, the between-network density contrast "
                "is weak on its own and the within-NY thinning curve carries "
                "the argument."
            )

    if ny_elev:
        atomic_write_csv(pl.DataFrame([ny_elev]), out_dir / "elevation_summary.csv")

    print(f"\nWrote audit CSVs to {out_dir}")
    print(
        "\nNOT recoverable from this product: range-gate rejection counts. "
        "The gates are applied inside the formatter before the parquet is "
        "written, so rejected values are indistinguishable from missing ones "
        "here. If Table 2 needs them, the formatter must log them; check "
        "qc_report_ny.csv first."
    )


if __name__ == "__main__":
    sys.exit(main())
