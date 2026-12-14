"""
Gap detection and classification for station observations.

Every station/variable/timestamp triple is in one of four states:

* **Observed**: value present and passed QC.
* **Type A gap** (≤ 1 hr): short outage, typically a single dropped record.
  Fillable by shape-preserving interpolation.
* **Type B gap** (1–24 hr): medium outage, typically a sensor reboot or
  power glitch. Fillable by a Kalman smoother conditioned on nearby
  stations.
* **Type C gap** (> 24 hr): extended outage or station offline. Requires
  the conditional diffusion imputer.
* **Type D gap**: variable-specific gap — the station is reporting other
  variables at the same timestamp. Use cross-variable regression.

The output is a long-format DataFrame ``(station_id, time, variable,
gap_type, run_length, run_id)`` that drives the strategy router.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


# Numeric codes are used in Parquet/Zarr so the column packs into uint8.
GAP_OBSERVED = np.uint8(0)
GAP_TYPE_A = np.uint8(1)   # short          ≤  1 hr
GAP_TYPE_B = np.uint8(2)   # medium    1 hr <    ≤ 24 hr
GAP_TYPE_C = np.uint8(3)   # long           > 24 hr
GAP_TYPE_D = np.uint8(4)   # sensor-specific (other vars present same time)

GAP_LABELS = {
    GAP_OBSERVED: "observed",
    GAP_TYPE_A: "short",
    GAP_TYPE_B: "medium",
    GAP_TYPE_C: "long",
    GAP_TYPE_D: "sensor_specific",
}


@dataclass(frozen=True)
class GapDetectorConfig:
    """Thresholds (in minutes) that delineate the gap classes."""
    short_max_min: int = 60
    medium_max_min: int = 24 * 60
    # Within Type D, we additionally require ≥ this fraction of *other*
    # variables to be observed at the same timestamp to qualify as
    # sensor-specific (otherwise it's just a normal gap).
    type_d_min_coverage: float = 0.5


# --------------------------------------------------------------------------- #
#  Run-length labelling                                                       #
# --------------------------------------------------------------------------- #
def _label_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign a run-id to every contiguous True block in ``mask``.

    Returns
    -------
    run_id : int32 array same length as ``mask`` (0 outside any run).
    run_len : int32 array same length, repeating the run length on each
        element inside that run.
    """
    n = len(mask)
    run_id = np.zeros(n, dtype=np.int32)
    run_len = np.zeros(n, dtype=np.int32)
    if n == 0 or not mask.any():
        return run_id, run_len

    diffs = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    for i, (s, e) in enumerate(zip(starts, ends), start=1):
        run_id[s:e] = i
        run_len[s:e] = e - s
    return run_id, run_len


# --------------------------------------------------------------------------- #
#  Main API                                                                   #
# --------------------------------------------------------------------------- #
def classify_gaps(
    df: pl.DataFrame,
    cfg: Optional[GapDetectorConfig] = None,
    cadence_minutes: int = 5,
) -> pl.DataFrame:
    """Add gap-classification columns to a long-format observation frame.

    Parameters
    ----------
    df
        Long DataFrame with columns at minimum:
        ``["station_id", "time", "variable", "value", "is_valid"]``.
        ``is_valid`` is the post-QC availability mask.
    cfg
        Thresholds. Defaults to ``GapDetectorConfig()``.
    cadence_minutes
        Native cadence of the time column (5 for raw Mesonet).

    Returns
    -------
    pl.DataFrame
        Same shape, with three new columns: ``gap_type`` (uint8),
        ``run_length`` (int32, in samples), ``run_id`` (int32, per
        station+variable).
    """
    cfg = cfg or GapDetectorConfig()
    short_max = cfg.short_max_min // cadence_minutes
    medium_max = cfg.medium_max_min // cadence_minutes

    # Per-timestamp coverage of *other* variables — needed to flag Type D.
    coverage = (
        df.group_by(["station_id", "time"])
        .agg(pl.col("is_valid").mean().alias("frac_other_valid"))
    )
    df = df.join(coverage, on=["station_id", "time"], how="left")

    # Process each (station, variable) group independently in Python because
    # run-length encoding is awkward in pure Polars expressions.
    out_frames: list[pl.DataFrame] = []
    grouped = df.sort(["station_id", "variable", "time"]).group_by(
        ["station_id", "variable"], maintain_order=True
    )
    for (sid, var), grp in grouped:
        missing = (~grp["is_valid"]).to_numpy()
        run_id, run_len = _label_runs(missing)

        gap_type = np.full(len(grp), GAP_OBSERVED, dtype=np.uint8)
        is_gap = missing
        short = is_gap & (run_len <= short_max)
        medium = is_gap & (run_len > short_max) & (run_len <= medium_max)
        long_ = is_gap & (run_len > medium_max)

        gap_type[short] = GAP_TYPE_A
        gap_type[medium] = GAP_TYPE_B
        gap_type[long_] = GAP_TYPE_C

        # Promote to Type D when other variables ARE present at the same time.
        coverage_arr = grp["frac_other_valid"].to_numpy()
        sensor_specific = is_gap & (coverage_arr >= cfg.type_d_min_coverage)
        gap_type[sensor_specific] = GAP_TYPE_D

        out_frames.append(
            grp.with_columns(
                pl.Series("gap_type", gap_type),
                pl.Series("run_length", run_len),
                pl.Series("run_id", run_id),
            )
        )

    return pl.concat(out_frames).drop("frac_other_valid")


def gap_summary(df: pl.DataFrame) -> pl.DataFrame:
    """Per-variable counts of each gap class — useful for reports."""
    return (
        df.group_by(["variable", "gap_type"])
        .agg(pl.len().alias("n_samples"))
        .with_columns(
            pl.col("gap_type")
            .map_elements(lambda x: GAP_LABELS[np.uint8(x)], return_dtype=pl.Utf8)
            .alias("label")
        )
        .sort(["variable", "gap_type"])
    )
