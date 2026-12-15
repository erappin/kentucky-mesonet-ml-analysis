"""
mesonet_loader.py
=================

Loads Kentucky Mesonet station CSVs and produces a clean, time-aligned
long-format table plus a per-station / per-variable / per-timestamp
availability mask.

Design notes
------------
* One CSV per station in the configured directory. We do not assume
  any particular filename convention beyond ``<station_id>.csv``.
* CSVs are read with Polars for speed; the merged table is exported
  as Parquet for downstream use.
* QC is applied here, not in the model. We never silently impute —
  rejected values are flagged in the availability mask and dropped
  from the long table.
* Stations and sensors can drop in and out. Nothing here is allowed
  to crash because a station was offline for part of the period.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Variable schema
# ---------------------------------------------------------------------
# Maps the internal canonical name to the column names that Kentucky
# Mesonet CSVs are known to use. We accept several aliases per column
# because the export format has changed over the years.

CANONICAL_TO_ALIASES: dict[str, tuple[str, ...]] = {
    "timestamp_utc":       ("UTCTimestampCollected", "utc_time", "TIMESTAMP", "datetime"),
    "station_id":          ("NetSiteAbbrev", "NET", "station", "STID", "site_id"),
    "air_temperature":     ("TAIR", "TempOut", "AirTemp", "T"),
    "dew_point":           ("DWPT", "Dewpoint", "Td"),
    "relative_humidity":   ("RELH", "RH", "Humidity"),
    "station_pressure":    ("PRES", "StationPressure", "PS"),
    "precip_5min":         ("PRCP", "PREC", "Rainfall", "Precip5"),
    "solar_radiation":     ("SRAD", "SolarRad", "ShortwaveDown"),
    "wind_speed_10m":      ("WSPD", "WS_10m", "WindSpeed10"),
    "wind_direction_10m":  ("WDIR", "WD_10m", "WindDir10"),
    "wind_gust_5min":      ("WSMX", "GustMax5", "WG5"),
}

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "air_temperature":     (-40.0, 50.0),
    "dew_point":           (-50.0, 35.0),
    "relative_humidity":   (0.0, 100.0),
    "station_pressure":    (850.0, 1050.0),
    "precip_5min":         (0.0, 100.0),
    "solar_radiation":     (0.0, 1400.0),
    "wind_speed_10m":      (0.0, 75.0),
    "wind_direction_10m":  (0.0, 360.0),
    "wind_gust_5min":      (0.0, 100.0),
}

STEP_THRESHOLDS: dict[str, float] = {
    "air_temperature": 10.0,
    "dew_point": 10.0,
    "relative_humidity": 30.0,
    "station_pressure": 5.0,
    "wind_speed_10m": 20.0,
}

PERSISTENCE_MAX_STEPS: dict[str, int] = {
    "air_temperature": 60,
    "dew_point": 60,
    "relative_humidity": 60,
    "wind_speed_10m": 36,
}


@dataclass
class MesonetMetadata:
    """Per-station static information."""
    station_id: str
    latitude: float
    longitude: float
    elevation_m: float


# ---------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------

def _resolve_columns(df: pl.DataFrame) -> dict[str, str]:
    """Map canonical names to whichever column name is present."""
    resolved: dict[str, str] = {}
    cols_lower = {c.lower(): c for c in df.columns}
    for canon, aliases in CANONICAL_TO_ALIASES.items():
        for alias in aliases:
            if alias.lower() in cols_lower:
                resolved[canon] = cols_lower[alias.lower()]
                break
    return resolved


def load_station_csv(path: Path, station_id: str | None = None) -> pl.DataFrame:
    """Read a single station CSV into a canonical long-form DataFrame.

    Kentucky Mesonet exports carry a *two-row* header: row 1 has the
    machine-readable column codes (``UTCTimestampCollected``, ``TAIR``,
    etc.) and row 2 has the human-readable labels (``Timestamp``,
    ``Air Temperature (°C)``, etc.). We read row 1 as the header and
    detect+skip row 2 by checking whether its values look like data.

    Returns
    -------
    polars.DataFrame
        Columns: timestamp_utc (Datetime UTC), station_id (str),
        and one column per available variable. Missing variables are
        absent from the DataFrame rather than filled with NaN.
    """
    log.debug("Reading %s", path)
    # First pass: read with everything as strings so we don't lose
    # information when Polars sees a label-row that breaks its dtype
    # inference. We do dtype work ourselves after stripping the second
    # header row.
    raw = pl.read_csv(path, infer_schema_length=0)        # all columns -> Utf8

    resolved = _resolve_columns(raw)
    if "timestamp_utc" not in resolved:
        raise ValueError(
            f"{path}: no recognized timestamp column. "
            f"Columns in file: {list(raw.columns)}. "
            f"Aliases recognized: {CANONICAL_TO_ALIASES['timestamp_utc']}."
        )

    # Detect a duplicate label-row: if the first row's timestamp cell is
    # not parseable as a date but the second row's is, drop the first row.
    ts_col_raw = resolved["timestamp_utc"]
    if len(raw) >= 1:
        first_ts = raw[ts_col_raw][0]
        if first_ts is not None and not _looks_like_timestamp(first_ts):
            log.debug("Dropping label row from %s (saw %r in timestamp col)",
                      path.name, first_ts)
            raw = raw.slice(1)

    rename_map = {resolved[c]: c for c in resolved}
    df = raw.rename(rename_map).select(list(rename_map.values()))

    # Coerce timestamp. Polars' try_parse_dates handles ISO formats natively
    # but is conservative — anything non-ISO is left as a string. We try a
    # small list of common Mesonet formats explicitly before giving up.
    n_before = len(df)
    ts_dtype = df.schema["timestamp_utc"]

    if ts_dtype == pl.Datetime:
        # Already parsed by read_csv. Ensure UTC.
        df = df.with_columns(
            pl.col("timestamp_utc").cast(pl.Datetime("us", time_zone="UTC"), strict=False)
        )
    elif ts_dtype in (pl.Utf8, pl.String):
        # Try a list of explicit formats, picking the first that yields a
        # non-empty parsed column.
        formats = [
            "%Y-%m-%d %H:%M:%S",          # 2024-07-12 14:35:00
            "%Y-%m-%dT%H:%M:%S",          # 2024-07-12T14:35:00
            "%Y-%m-%dT%H:%M:%SZ",         # 2024-07-12T14:35:00Z
            "%Y-%m-%d %H:%M:%S%.f",       # with fractional seconds
            "%Y-%m-%d %H:%M",             # minute precision
            "%m/%d/%Y %H:%M:%S",          # US m/d/Y
            "%m/%d/%Y %H:%M",
            "%Y%m%d%H%M%S",               # compact
            "%Y%m%d %H%M%S",
        ]
        parsed = None
        for fmt in formats:
            try:
                attempt = df.with_columns(
                    pl.col("timestamp_utc")
                      .str.strptime(pl.Datetime("us"), format=fmt, strict=False)
                      .dt.replace_time_zone("UTC")
                )
                non_null = attempt["timestamp_utc"].is_not_null().sum()
                if non_null > 0:
                    parsed = attempt
                    log.debug("Parsed %s with format %r (%d rows)", path.name, fmt, non_null)
                    break
            except Exception:
                continue
        if parsed is None:
            # Final attempt: let Polars guess.
            try:
                df = df.with_columns(
                    pl.col("timestamp_utc")
                      .str.to_datetime(strict=False, time_unit="us")
                      .dt.replace_time_zone("UTC")
                )
            except Exception as e:
                sample = df["timestamp_utc"].head(3).to_list()
                raise ValueError(
                    f"{path}: cannot parse timestamp_utc column. "
                    f"First values: {sample}. "
                    f"Tried formats: {formats}. "
                    f"Polars error: {e}"
                )
        else:
            df = parsed
    else:
        sample = df["timestamp_utc"].head(3).to_list()
        raise ValueError(
            f"{path}: timestamp_utc has unexpected dtype {ts_dtype}. "
            f"First values: {sample}."
        )

    df = df.drop_nulls("timestamp_utc")
    n_after = len(df)
    if n_after == 0:
        sample = raw[resolved["timestamp_utc"]].head(3).to_list()
        raise ValueError(
            f"{path}: timestamp parsing dropped all {n_before} rows. "
            f"First raw values: {sample}. "
            f"Add the correct strftime format to the `formats` list in "
            f"load_station_csv()."
        )

    # Cast variable columns from Utf8 -> Float32 (we read everything as
    # string in the first pass to avoid the label-row dtype-inference trap).
    var_cols = [c for c in df.columns
                if c not in ("timestamp_utc", "station_id")]
    if var_cols:
        df = df.with_columns([
            pl.col(c).cast(pl.Float32, strict=False) for c in var_cols
        ])

    # Assign station_id if not present in file
    if "station_id" not in df.columns:
        sid = station_id or path.stem
        df = df.with_columns(pl.lit(sid).alias("station_id"))

    df = df.with_columns(pl.col("station_id").cast(pl.Utf8))
    return df.sort(["station_id", "timestamp_utc"])


_TS_LIKE_RE = re.compile(
    r"^\s*\d{2,4}[-/]\d{1,2}[-/]\d{1,4}[ T]\d{1,2}:\d{2}"
    r"|^\s*\d{8,14}"
)


def _looks_like_timestamp(value: str) -> bool:
    """Cheap heuristic: does this string contain a date-like pattern?

    Used to distinguish a real timestamp row (e.g. ``2021-01-01 00:00:00``)
    from a human-readable label row (e.g. ``Timestamp``).
    """
    if not isinstance(value, str):
        return False
    return _TS_LIKE_RE.search(value) is not None


def load_all_stations(csv_dir: Path, pattern: str = "*.csv") -> pl.DataFrame:
    """Load every station CSV under ``csv_dir`` and concatenate.

    Sidecar files matching common metadata patterns (``*Sites*``,
    ``*metadata*``, ``stations.csv``) are skipped rather than treated as
    station observations.

    If every file fails to parse, the function raises a RuntimeError
    that includes the columns of the first failing file, so the user
    can extend ``CANONICAL_TO_ALIASES`` without having to debug the
    silent-empty-frame case.
    """
    csv_dir = Path(csv_dir)
    all_paths = sorted(csv_dir.glob(pattern))
    if not all_paths:
        raise FileNotFoundError(f"No CSV files matched {csv_dir}/{pattern}")

    metadata_re = re.compile(r"(Sites|metadata|stations)", re.IGNORECASE)
    paths = [p for p in all_paths if not metadata_re.search(p.name)]
    skipped_meta = [p.name for p in all_paths if metadata_re.search(p.name)]
    if skipped_meta:
        log.info("Skipping %d metadata sidecar file(s): %s",
                 len(skipped_meta), ", ".join(skipped_meta))

    frames: list[pl.DataFrame] = []
    first_failure: tuple[Path, list[str], str] | None = None
    n_failures = 0
    for p in paths:
        try:
            frames.append(load_station_csv(p, station_id=p.stem))
        except Exception as e:
            n_failures += 1
            if first_failure is None:
                try:
                    cols = pl.read_csv(p, n_rows=0).columns
                except Exception:
                    cols = []
                first_failure = (p, cols, str(e))
            log.warning("Skipping %s: %s", p, e)

    if not frames:
        # Total failure — give the user the actual headers so they can
        # extend CANONICAL_TO_ALIASES without playing detective.
        if first_failure is not None:
            p, cols, msg = first_failure
            raise RuntimeError(
                f"All {n_failures} station CSV(s) failed to parse. "
                f"First failure on {p.name}: {msg}\n"
                f"Columns found in that file: {cols}\n"
                f"Edit CANONICAL_TO_ALIASES in {Path(__file__).name} to "
                f"include your CSV's column names, then re-run."
            )
        raise RuntimeError(f"No usable station CSVs in {csv_dir}.")

    log.info("Successfully parsed %d/%d station CSV(s)",
             len(frames), len(paths))
    return pl.concat(frames, how="diagonal_relaxed").sort(
        ["station_id", "timestamp_utc"]
    )


# ---------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------

def apply_range_check(df: pl.DataFrame, variables: Iterable[str] | None = None) -> pl.DataFrame:
    """Set out-of-range physical values to null.

    Range bounds are read from :data:`PHYSICAL_BOUNDS`.
    """
    variables = variables or [v for v in PHYSICAL_BOUNDS if v in df.columns]
    exprs: list[pl.Expr] = []
    for v in variables:
        lo, hi = PHYSICAL_BOUNDS[v]
        exprs.append(
            pl.when((pl.col(v) >= lo) & (pl.col(v) <= hi))
              .then(pl.col(v))
              .otherwise(None)
              .alias(v)
        )
    return df.with_columns(exprs)


def apply_step_check(df: pl.DataFrame) -> pl.DataFrame:
    """Null values that jump too far from the previous valid value at a station."""
    out = df
    for v, thr in STEP_THRESHOLDS.items():
        if v not in df.columns:
            continue
        prev = pl.col(v).shift(1).over("station_id")
        jump = (pl.col(v) - prev).abs()
        out = out.with_columns(
            pl.when(jump <= thr).then(pl.col(v)).otherwise(None).alias(v)
        )
    return out


def apply_persistence_check(df: pl.DataFrame) -> pl.DataFrame:
    """Null out runs of identical values longer than the per-variable threshold.

    A stuck sensor is the classic failure mode this catches.
    """
    out = df
    for v, max_run in PERSISTENCE_MAX_STEPS.items():
        if v not in df.columns:
            continue
        is_same = (pl.col(v) == pl.col(v).shift(1)).over("station_id").fill_null(False)
        # cumulative count of consecutive equals
        run_id = (~is_same).cum_sum().over("station_id")
        run_len = pl.len().over(["station_id", run_id])
        out = out.with_columns(
            pl.when(run_len <= max_run).then(pl.col(v)).otherwise(None).alias(v)
        )
    return out


def apply_spatial_buddy_check(
    df: pl.DataFrame,
    metadata: pd.DataFrame,
    variable: str,
    n_neighbors: int = 6,
    n_sigma: float = 4.0,
) -> pl.DataFrame:
    """Reject values that disagree strongly with their neighbors.

    For each (station, time) we form an inverse-distance estimate from
    the nearest ``n_neighbors`` *other* stations that report a valid
    value at that timestamp, then reject if the absolute residual
    exceeds ``n_sigma`` robust standard deviations of the residual
    distribution at that timestamp.

    This is implemented per-timestamp and is O(N_stations^2) per step.
    With ~80 stations that is fine; if Kentucky doubles station count
    we should switch to a KD-tree.
    """
    if variable not in df.columns:
        return df

    pdf = df.select(["station_id", "timestamp_utc", variable]).to_pandas()
    meta = metadata.set_index("station_id")[["latitude", "longitude"]]
    pdf = pdf.join(meta, on="station_id")

    reject_keys: set[tuple[str, pd.Timestamp]] = set()

    for ts, g in pdf.dropna(subset=[variable]).groupby("timestamp_utc"):
        if len(g) < n_neighbors + 1:
            continue
        # haversine in radians is overkill at KY scale; planar lat/lon
        # weighted by 111 km/deg is more than good enough.
        lats = g["latitude"].to_numpy()
        lons = g["longitude"].to_numpy()
        vals = g[variable].to_numpy()
        ids  = g["station_id"].to_numpy()

        dlat = (lats[:, None] - lats[None, :]) * 111.0
        dlon = (lons[:, None] - lons[None, :]) * 111.0 * np.cos(np.deg2rad(lats[:, None]))
        d    = np.sqrt(dlat**2 + dlon**2)
        np.fill_diagonal(d, np.inf)

        idx = np.argpartition(d, n_neighbors, axis=1)[:, :n_neighbors]
        w   = 1.0 / np.maximum(np.take_along_axis(d, idx, axis=1), 1e-3)
        nv  = vals[idx]
        est = (w * nv).sum(axis=1) / w.sum(axis=1)
        res = vals - est

        # robust sigma via MAD
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        sigma = 1.4826 * mad
        bad = np.abs(res) > n_sigma * sigma
        for sid in ids[bad]:
            reject_keys.add((sid, pd.Timestamp(ts)))

    if not reject_keys:
        return df

    # Apply rejections back to the polars frame
    bad_df = pl.DataFrame(
        {"station_id": [k[0] for k in reject_keys],
         "timestamp_utc": [k[1] for k in reject_keys]}
    ).with_columns(
        pl.col("timestamp_utc").cast(pl.Datetime("us", time_zone="UTC"))
    ).with_columns(pl.lit(True).alias("_buddy_bad"))

    out = df.join(bad_df, on=["station_id", "timestamp_utc"], how="left")
    out = out.with_columns(
        pl.when(pl.col("_buddy_bad").is_null()).then(pl.col(variable))
          .otherwise(None).alias(variable)
    ).drop("_buddy_bad")
    return out


def run_full_qc(df: pl.DataFrame, metadata: pd.DataFrame) -> pl.DataFrame:
    """Apply range, step, persistence, and buddy checks in order."""
    df = apply_range_check(df)
    df = apply_step_check(df)
    df = apply_persistence_check(df)
    for v in ("air_temperature", "dew_point", "station_pressure", "wind_speed_10m"):
        df = apply_spatial_buddy_check(df, metadata, v)
    return df


# ---------------------------------------------------------------------
# Temporal resampling to analysis cadence
# ---------------------------------------------------------------------

def resample_to_cadence(
    df: pl.DataFrame,
    cadence_min: int = 60,
    min_valid_frac: float = 8 / 12,
) -> pl.DataFrame:
    """Resample 5-minute station data to the analysis cadence.

    Aggregations match what the methodology document specifies:
      * temp/Td/RH/pressure: mean, requiring ``min_valid_frac`` coverage
      * wind: vector mean of u, v
      * gust: max
      * precipitation: sum
      * solar: mean
    """
    every = f"{cadence_min}m"

    # Decompose wind to u, v for vector averaging.
    if "wind_speed_10m" in df.columns and "wind_direction_10m" in df.columns:
        wd_rad = (pl.col("wind_direction_10m") * np.pi / 180.0)
        df = df.with_columns([
            (-pl.col("wind_speed_10m") * wd_rad.sin()).alias("_u"),
            (-pl.col("wind_speed_10m") * wd_rad.cos()).alias("_v"),
        ])

    agg = []
    for var in ("air_temperature", "dew_point", "relative_humidity",
                "station_pressure", "solar_radiation"):
        if var in df.columns:
            agg.append(pl.col(var).mean().alias(var))
            agg.append(pl.col(var).is_not_null().mean().alias(f"{var}_valid_frac"))
    if "_u" in df.columns:
        agg.append(pl.col("_u").mean().alias("_u"))
        agg.append(pl.col("_v").mean().alias("_v"))
    if "_u" in df.columns:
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
                   .alias("precip_5min_valid_frac"))

    out = (
        df.sort("timestamp_utc")
          .group_by_dynamic("timestamp_utc", every=every, group_by="station_id")
          .agg(agg)
    )

    # Recompose wind speed and direction
    if "_u" in out.columns:
        u = pl.col("_u")
        v = pl.col("_v")
        out = out.with_columns([
            (u**2 + v**2).sqrt().alias("wind_speed_10m"),
            ((pl.arctan2(-u, -v) * 180.0 / np.pi + 360.0) % 360.0).alias("wind_direction_10m"),
        ]).drop(["_u", "_v"])

    # Null out aggregates that don't meet the coverage threshold.
    # precip/gust/wind included: sum and max over sparse or empty slot
    # sets must not masquerade as fully observed hours (precip sum over
    # ZERO slots even fabricates a 0.0; see 2026-08 provenance audit).
    for var in ("air_temperature", "dew_point", "relative_humidity",
                "station_pressure", "solar_radiation",
                "wind_gust_5min", "precip_5min"):
        col_vf = f"{var}_valid_frac"
        if col_vf in out.columns:
            thresh = min_valid_frac if var == "precip_5min" else min_valid_frac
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
        out = out.drop("_uv_valid_frac")

    return out


# ---------------------------------------------------------------------
# Availability mask
# ---------------------------------------------------------------------

def build_availability_mask(
    df: pl.DataFrame,
    variables: Iterable[str],
) -> pl.DataFrame:
    """Return a (station, time, variable) availability mask as a long table."""
    cols = ["station_id", "timestamp_utc"] + [v for v in variables if v in df.columns]
    sub = df.select(cols)
    mask = sub.with_columns([
        pl.col(v).is_not_null().alias(v) for v in variables if v in sub.columns
    ])
    return mask


# ---------------------------------------------------------------------
#  MesonetLoader — class wrapper used by the rest of the codebase
# ---------------------------------------------------------------------
#
#  The functions above are intentionally stateless so they can be tested
#  in isolation. The class below is the public API that the inference
#  runner, the gap-filling runner, and the CLI all import. It composes
#  the functions into the two operations the rest of the pipeline asks
#  for:
#
#      build_cache(years, out_path, dt_minutes)
#          end-to-end: discover CSVs -> read -> QC -> resample ->
#          pivot to long format -> write Parquet.
#
#      snapshot(t)
#          read the cached Parquet (lazily, once) and return a
#          per-station table of the variables that are valid at time t,
#          joined with the station metadata so downstream feature code
#          can run k-NN / IDW immediately.
# ---------------------------------------------------------------------

# Canonical-long-name -> short-name mapping used in the output cache.
# Short names line up with the imputation and projection modules and
# with the `variables:` block in config/config.yaml.
SHORT_NAME: dict[str, str] = {
    "air_temperature":     "T",
    "dew_point":           "Td",
    "relative_humidity":   "RH",
    "station_pressure":    "P_sta",
    "precip_5min":         "precip",
    "solar_radiation":     "swdn",
    "wind_speed_10m":      "ws10",
    "wind_direction_10m":  "wd10",
    "wind_gust_5min":      "wgust",
}


@dataclass
class MesonetLoader:
    """Orchestrator around the CSV reader, QC stages, and resampler.

    Parameters
    ----------
    data_dir
        Directory containing one CSV per station.
    qc_cfg
        Either an ``OmegaConf`` node or any object with the attributes
        ``buddy_check.n_neighbors`` and ``buddy_check.n_sigma``. Used to
        parametrise the spatial buddy check; the other QC thresholds are
        read from the module-level dictionaries at the top of this file.
    metadata_csv
        Optional path to a station metadata CSV with at least the
        columns ``station_id, latitude, longitude, elevation_m``. If
        omitted, the loader looks for ``<data_dir>/_metadata/stations.csv``.
        If that is also missing the buddy check is skipped (with a
        warning).
    """

    data_dir: Path
    qc_cfg: object = None
    metadata_csv: Path | None = None

    # Internal state set lazily.
    _cache_path: Path | None = None
    _metadata_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------ #
    #  Metadata                                                          #
    # ------------------------------------------------------------------ #
    def _resolve_metadata_path(self) -> Path | None:
        if self.metadata_csv is not None and Path(self.metadata_csv).exists():
            return Path(self.metadata_csv)
        default = Path(self.data_dir) / "_metadata" / "stations.csv"
        if default.exists():
            return default
        return None

    def load_metadata(self) -> pd.DataFrame:
        """Return per-station metadata as a pandas DataFrame.

        If no metadata file is found, returns an empty DataFrame with the
        expected columns. Downstream code is expected to check whether
        the frame is empty before relying on lat/lon.
        """
        if self._metadata_df is not None:
            return self._metadata_df
        path = self._resolve_metadata_path()
        if path is None:
            log.warning(
                "No station metadata CSV found at %s or %s; spatial buddy "
                "check will be skipped and snapshot() will not include "
                "lat/lon. Provide one with columns "
                "[station_id, latitude, longitude, elevation_m].",
                self.metadata_csv,
                Path(self.data_dir) / "_metadata" / "stations.csv",
            )
            self._metadata_df = pd.DataFrame(
                columns=["station_id", "latitude", "longitude", "elevation_m"]
            )
            return self._metadata_df

        md = pd.read_csv(path)
        # Tolerate common column-name variants with case-insensitive matching.
        rename_lookup = {
            "stid": "station_id", "id": "station_id", "site_id": "station_id",
            "netsiteabbrev": "station_id", "station": "station_id",
            "lat": "latitude", "latitude": "latitude",
            "lon": "longitude", "long": "longitude", "lng": "longitude",
            "longitude": "longitude",
            "elev": "elevation_m_raw", "elevation": "elevation_m_raw",
            "elev(ft)": "elevation_ft_raw", "elev_ft": "elevation_ft_raw",
            "elevation_ft": "elevation_ft_raw",
            "elev(m)": "elevation_m_raw", "elev_m": "elevation_m_raw",
            "elevation_m": "elevation_m_raw",
        }
        actual_rename = {}
        for col in md.columns:
            key = col.strip().lower().replace(" ", "")
            if key in rename_lookup:
                actual_rename[col] = rename_lookup[key]
        md = md.rename(columns=actual_rename)

        # Handle elevation units: keep metres as metres, convert feet to metres.
        if "elevation_ft_raw" in md.columns:
            md["elevation_m"] = md["elevation_ft_raw"].astype(float) * 0.3048
            md = md.drop(columns=["elevation_ft_raw"])
        elif "elevation_m_raw" in md.columns:
            md["elevation_m"] = md["elevation_m_raw"].astype(float)
            md = md.drop(columns=["elevation_m_raw"])

        required = {"station_id", "latitude", "longitude"}
        missing = required - set(md.columns)
        if missing:
            raise ValueError(
                f"Station metadata at {path} is missing required columns: {missing}. "
                f"Found columns: {list(md.columns)}. "
                f"Recognized aliases (case-insensitive): {sorted(set(rename_lookup.values()))}."
            )
        if "elevation_m" not in md.columns:
            md["elevation_m"] = np.nan
        self._metadata_df = md[["station_id", "latitude", "longitude", "elevation_m"]]
        log.info("Loaded metadata for %d stations from %s", len(md), path)
        return self._metadata_df

    # ------------------------------------------------------------------ #
    #  build_cache                                                       #
    # ------------------------------------------------------------------ #
    def build_cache(
        self,
        years: list[int],
        out_path: str | Path,
        dt_minutes: int = 60,
        min_valid_frac: float = 8 / 12,
    ) -> Path:
        """Run the full ingestion pipeline and write a long-format cache.

        Output Parquet schema:

            station_id  : str
            time        : datetime[us, UTC]
            variable    : str   (short canonical name: T, Td, RH, ...)
            value       : f32
            is_valid    : bool  (True iff value is not null after QC)
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        log.info("Reading all station CSVs from %s ...", self.data_dir)
        wide = load_all_stations(Path(self.data_dir))
        log.info("Loaded %d raw rows across %d stations",
                 len(wide), wide["station_id"].n_unique())

        # ------- Filter by year ------- #
        wide = wide.filter(pl.col("timestamp_utc").dt.year().is_in(years))
        log.info("After year filter %s: %d rows", years, len(wide))
        if len(wide) == 0:
            raise RuntimeError(
                f"No rows remain after filtering to years={years}. "
                f"Inspect the timestamp parsing in load_station_csv() or "
                f"check that the CSV directory contains data for these years."
            )

        # ------- QC ------- #
        metadata = self.load_metadata()
        if len(metadata) == 0:
            log.warning("Skipping spatial buddy check (no metadata).")
            wide = apply_range_check(wide)
            wide = apply_step_check(wide)
            wide = apply_persistence_check(wide)
        else:
            wide = run_full_qc(wide, metadata)
        log.info("QC complete.")

        # ------- Resample to analysis cadence ------- #
        wide = resample_to_cadence(
            wide, cadence_min=dt_minutes, min_valid_frac=min_valid_frac,
        )
        log.info("Resampled to %d-min cadence: %d rows", dt_minutes, len(wide))

        # ------- Pivot wide -> long ------- #
        value_cols = [c for c in SHORT_NAME if c in wide.columns]
        long_df = (
            wide.melt(
                id_vars=["station_id", "timestamp_utc"],
                value_vars=value_cols,
                variable_name="_long_var",
                value_name="value",
            )
            .with_columns(
                pl.col("_long_var").replace_strict(SHORT_NAME).alias("variable"),
                pl.col("timestamp_utc").alias("time"),
                pl.col("value").cast(pl.Float32),
                pl.col("value").is_not_null().alias("is_valid"),
            )
            .drop(["_long_var", "timestamp_utc"])
            .select(["station_id", "time", "variable", "value", "is_valid"])
            .sort(["station_id", "variable", "time"])
        )

        long_df.write_parquet(out_path, compression="zstd")
        self._cache_path = out_path
        log.info("Wrote cache to %s (%d rows, %d distinct stations)",
                 out_path, len(long_df), long_df["station_id"].n_unique())
        return out_path

    # ------------------------------------------------------------------ #
    #  snapshot                                                          #
    # ------------------------------------------------------------------ #
    def set_cache_path(self, path: str | Path) -> None:
        """Tell the loader where the cached Parquet lives (for snapshot)."""
        self._cache_path = Path(path)

    def snapshot(self, t) -> pd.DataFrame:
        """Return per-station valid observations at time ``t``.

        Output is a pandas DataFrame with one row per station and columns
        ``station_id, latitude, longitude, elevation_m, <var>, <var>_valid, ...``
        for every variable in the cache. The ``empty`` attribute is True
        when no station reports any valid value at ``t``.
        """
        if self._cache_path is None:
            raise RuntimeError(
                "snapshot() called before set_cache_path() or build_cache(). "
                "Either build the cache first or pass its path explicitly via "
                "MesonetLoader.set_cache_path()."
            )
        t = pd.Timestamp(t)
        # Polars datetime comparison needs a matching tz-aware value.
        scan = pl.scan_parquet(self._cache_path)
        sub = scan.filter(pl.col("time") == t).collect()
        if len(sub) == 0:
            return pd.DataFrame()

        # Wide pivot per station.
        wide = sub.pivot(values="value", index="station_id", on="variable")
        valid = sub.pivot(values="is_valid", index="station_id", on="variable")
        valid = valid.rename({c: f"{c}_valid" for c in valid.columns if c != "station_id"})
        out = wide.join(valid, on="station_id", how="left").to_pandas()

        meta = self.load_metadata()
        if len(meta):
            out = out.merge(meta, on="station_id", how="left")
        return out
