"""
feature_engineering.py
======================

Build the per-cell feature stack consumed by all models.

Three groups of features are produced here:

* Static per-cell features (loaded once from the static Zarr).
* Per-cell, per-time covariate features (HRRR, satellite, etc.).
* Per-cell, per-time observation features built from the currently
  valid stations: k-nearest distances, k-nearest values, an IDW
  estimate, and the IDW residual against HRRR.

The observation features are what turn "downscaling" into
"interpolation". They give the model a strong, locally adaptive prior
that anchors the field on the actual sensors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree


def _pl_utc_times(times) -> "pl.Series":
    """Any datetime-like sequence -> tz-aware UTC polars Series matching
    the cache's Datetime(us, UTC) column, for is_in filters."""
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return pl.Series("time", idx).dt.cast_time_unit("us")


def _utc_index(times) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

log = logging.getLogger(__name__)


@dataclass
class StationSnapshot:
    """All valid station observations at one analysis time, one variable."""
    station_ids: np.ndarray    # (n,) of station IDs
    xy: np.ndarray             # (n, 2) projected coordinates in meters
    elevation: np.ndarray      # (n,)
    values: np.ndarray         # (n,) the variable being interpolated


# ---------------------------------------------------------------------
# K-nearest-station features
# ---------------------------------------------------------------------

def knn_station_features(
    snap: StationSnapshot,
    grid_xy: np.ndarray,           # (H*W, 2)
    grid_elev: np.ndarray,         # (H*W,)
    k: int = 8,
) -> dict[str, np.ndarray]:
    """For every grid cell, return features of its k nearest stations.

    Returned arrays each have shape (H*W, k) and are flattened over the
    spatial grid. The caller reshapes back to (H, W, k) for image models.
    """
    n_stations = len(snap.values)
    if n_stations == 0:
        # Degenerate: no anchors. Return all-nan features and an all-
        # zero validity mask so the model knows to fall back on
        # covariates only.
        shape = (grid_xy.shape[0], k)
        return {
            "knn_value":     np.full(shape, np.nan, np.float32),
            "knn_dist_m":    np.full(shape, np.nan, np.float32),
            "knn_delev_m":   np.full(shape, np.nan, np.float32),
            "knn_valid":     np.zeros(shape, np.float32),
        }

    k_eff = min(k, n_stations)
    tree = cKDTree(snap.xy)
    dist, idx = tree.query(grid_xy, k=k_eff)

    if k_eff < k:
        # pad with nans on the right so all returned arrays have width k
        pad = k - k_eff
        dist = np.concatenate(
            [dist, np.full((dist.shape[0], pad), np.nan)], axis=1
        )
        idx_pad = np.full((idx.shape[0], pad), -1, dtype=np.int64)
        idx = np.concatenate([idx, idx_pad], axis=1)

    valid = (idx >= 0).astype(np.float32)
    safe_idx = np.where(idx >= 0, idx, 0)

    values = np.where(valid > 0, snap.values[safe_idx], np.nan).astype(np.float32)
    elevs  = np.where(valid > 0, snap.elevation[safe_idx], np.nan).astype(np.float32)
    delev  = (grid_elev[:, None] - elevs).astype(np.float32)

    return {
        "knn_value":   values,
        "knn_dist_m":  dist.astype(np.float32),
        "knn_delev_m": delev,
        "knn_valid":   valid,
    }


# ---------------------------------------------------------------------
# Inverse-distance prior
# ---------------------------------------------------------------------

def idw_estimate(
    snap: StationSnapshot,
    grid_xy: np.ndarray,
    power: float = 2.0,
    min_dist_m: float = 50.0,
) -> np.ndarray:
    """Plain inverse-distance-weighted estimate at every grid cell.

    This is used both as a model input (the model learns when to trust
    it) and as a fallback baseline.
    """
    if len(snap.values) == 0:
        return np.full(grid_xy.shape[0], np.nan, np.float32)

    tree = cKDTree(snap.xy)
    # Use all stations — at <100 stations this is fast and avoids the
    # k-cutoff being a tunable.
    dist, idx = tree.query(grid_xy, k=len(snap.values))
    dist = np.maximum(dist, min_dist_m)
    w = 1.0 / (dist ** power)
    v = snap.values[idx]
    est = (w * v).sum(axis=1) / w.sum(axis=1)
    return est.astype(np.float32)


def idw_residual_against(
    idw: np.ndarray,
    covariate_field: np.ndarray,
) -> np.ndarray:
    """Element-wise residual of the IDW prior against a covariate (e.g. HRRR)."""
    return (idw - covariate_field).astype(np.float32)


# ---------------------------------------------------------------------
# Time and solar geometry encodings
# ---------------------------------------------------------------------

def time_encodings(t: pd.Timestamp) -> dict[str, float]:
    """Cyclic encodings of hour-of-day and day-of-year."""
    hod = t.hour + t.minute / 60.0
    doy = t.dayofyear
    return {
        "hod_sin": float(np.sin(2 * np.pi * hod / 24.0)),
        "hod_cos": float(np.cos(2 * np.pi * hod / 24.0)),
        "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
    }


def solar_geometry(
    t: pd.Timestamp,
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute cosine of solar zenith and solar azimuth for every cell.

    Uses NOAA's simplified formula. Accuracy is good enough (within a
    few tenths of a degree) for use as a feature and as a clear-sky
    normalization for solar radiation.
    """
    # day angle
    n = t.dayofyear
    gamma = 2 * np.pi * (n - 1 + (t.hour - 12) / 24.0) / 365.0

    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    # equation of time, minutes
    eqt = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    tst = (t.hour * 60 + t.minute + eqt + 4 * lon) % 1440
    ha = np.deg2rad(tst / 4.0 - 180.0)
    lat_r = np.deg2rad(lat)
    cos_sza = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
    cos_sza = np.clip(cos_sza, 0.0, 1.0)

    sin_az = -np.cos(decl) * np.sin(ha) / np.sqrt(1.0 - cos_sza**2 + 1e-9)
    cos_az = (np.sin(decl) - np.sin(lat_r) * cos_sza) / (
        np.cos(lat_r) * np.sqrt(1.0 - cos_sza**2 + 1e-9)
    )
    return {
        "cos_sza": cos_sza.astype(np.float32),
        "sin_saz": np.clip(sin_az, -1, 1).astype(np.float32),
        "cos_saz": np.clip(cos_az, -1, 1).astype(np.float32),
    }


def clearsky_ghi(cos_sza: np.ndarray, elev_m: np.ndarray) -> np.ndarray:
    """Simple Bird/Hulstrom-style clear-sky global horizontal irradiance.

    Returned in W m-2. Used to normalize solar_radiation training targets.
    """
    s0 = 1361.0
    # transmittance with weak elevation dependence
    tau = 0.7 ** ((1.0 / np.maximum(cos_sza, 0.05)) ** 0.678)
    tau = tau * (1.0 + 5e-5 * elev_m)            # ~5% per 1 km, rough
    return (s0 * cos_sza * tau).astype(np.float32)


# ---------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------

def build_feature_block(
    time: pd.Timestamp,
    grid_ds: xr.Dataset,
    static_ds: xr.Dataset,
    covariate_ds: xr.Dataset,
    station_snap: StationSnapshot,
    variable: str,
    hrrr_field_name: str | None,
    k: int = 8,
    idw_power: float = 2.0,
) -> xr.Dataset:
    """Assemble the full feature stack for one analysis time and one variable.

    Parameters
    ----------
    grid_ds : xr.Dataset
        Has coords ``x``, ``y``, and 2-D ``lat``, ``lon`` on the analysis grid.
    static_ds : xr.Dataset
        Static layers on the analysis grid.
    covariate_ds : xr.Dataset
        All dynamic covariates already sliced to ``time``.
    station_snap : StationSnapshot
        The currently valid stations for ``variable``.
    hrrr_field_name : str or None
        Name of the HRRR field to use as the residual reference for IDW.
    """
    H = grid_ds.sizes["y"]
    W = grid_ds.sizes["x"]
    xs = grid_ds["x"].values
    ys = grid_ds["y"].values
    XX, YY = np.meshgrid(xs, ys)
    grid_xy = np.stack([XX.ravel(), YY.ravel()], axis=1)
    grid_elev = static_ds["elevation"].values.ravel()
    grid_lat = grid_ds["lat"].values
    grid_lon = grid_ds["lon"].values

    # 1. K-nearest station features
    knn = knn_station_features(station_snap, grid_xy, grid_elev, k=k)
    knn_da = {
        name: (("y", "x", "k"), v.reshape(H, W, k))
        for name, v in knn.items()
    }

    # 2. IDW prior + residual against HRRR
    idw = idw_estimate(station_snap, grid_xy, power=idw_power).reshape(H, W)
    extras = {"idw_prior": (("y", "x"), idw)}
    if hrrr_field_name and hrrr_field_name in covariate_ds:
        hrrr_now = covariate_ds[hrrr_field_name].values
        extras["idw_residual_hrrr"] = (("y", "x"), (idw - hrrr_now).astype(np.float32))

    # 3. Time encodings
    te = time_encodings(time)
    for k_, v in te.items():
        extras[k_] = (("y", "x"), np.full((H, W), v, np.float32))

    # 4. Solar geometry
    sg = solar_geometry(time, grid_lat, grid_lon)
    for k_, v in sg.items():
        extras[k_] = (("y", "x"), v)

    # 5. Pass through static layers and dynamic covariates as-is.
    out = xr.Dataset(
        data_vars={**knn_da, **extras},
        coords={"x": xs, "y": ys, "k": np.arange(k)},
    )
    out = xr.merge([out, static_ds, covariate_ds]).expand_dims(time=[time])
    out.attrs["variable"] = variable
    return out


# ---------------------------------------------------------------------
#  Neighbour index used by the gap-filling runner
# ---------------------------------------------------------------------
#
#  The imputation runner needs two things that this index provides:
#
#    .mean_series(station_id, variable, times)
#        Mean of the K nearest valid stations for the given variable
#        at each timestamp. Used by the Kalman smoother for Type B.
#
#    .window_for(station_id, t_start, t_end, seq_len)
#        Centered window around a long outage, with the K nearest
#        stations' values+masks packed as side info for CSDI.
# ---------------------------------------------------------------------


from pathlib import Path
import polars as pl
from scipy.spatial import cKDTree


class NeighborIndex:
    """KD-tree-backed nearest-station lookup over the station cache."""

    def __init__(self, cache_path: Path, metadata: pd.DataFrame,
                 k: int = 8, cadence_minutes: int = 5):
        self.cache_path = Path(cache_path)
        self.metadata = metadata.set_index("station_id")
        self.k = k
        self.cadence_minutes = cadence_minutes
        # KD-tree on station lat/lon in planar approximation.
        lat = self.metadata["latitude"].to_numpy()
        lon = self.metadata["longitude"].to_numpy()
        coords = np.stack([lat, lon * np.cos(np.deg2rad(lat.mean()))], axis=-1)
        self.tree = cKDTree(coords)
        self._station_ids = self.metadata.index.to_numpy()

    # ------------------------------------------------------------------ #
    #  Public API                                                        #
    # ------------------------------------------------------------------ #
    def mean_series(self, station_id: str, variable: str,
                    times: np.ndarray) -> np.ndarray:
        """Return mean of K nearest stations' value for ``variable`` over ``times``."""
        if station_id not in self.metadata.index:
            return np.full(len(times), np.nan, dtype=np.float32)
        lat = self.metadata.loc[station_id, "latitude"]
        lon = self.metadata.loc[station_id, "longitude"]
        q = np.array([lat, lon * np.cos(np.deg2rad(lat))])
        k_eff = min(self.k + 1, len(self._station_ids))
        _, idx = self.tree.query(q, k=k_eff)
        idx = np.atleast_1d(idx)
        neighbours = [self._station_ids[i] for i in idx
                      if self._station_ids[i] != station_id][: self.k]
        if not neighbours:
            return np.full(len(times), np.nan, dtype=np.float32)
        df = (
            pl.scan_parquet(self.cache_path)
            .filter(
                (pl.col("station_id").is_in(neighbours))
                & (pl.col("variable") == variable)
                & (pl.col("time").is_in(_pl_utc_times(times)))
                & (pl.col("is_valid"))
            )
            .group_by("time")
            .agg(pl.col("value").mean().alias("neigh_mean"))
            .collect()
        )
        if df.is_empty():
            return np.full(len(times), np.nan, dtype=np.float32)
        m = {pd.Timestamp(k): v for k, v in
             zip(df["time"].to_list(), df["neigh_mean"].to_list())}
        return np.array([m.get(t, np.nan) for t in _utc_index(times)],
                        dtype=np.float32)

    def window_for(self, station_id: str, t_start, t_end, seq_len: int):
        """Build a CSDI-shaped window around a long gap.

        Returns a dict with keys ``values``, ``mask``, ``target``,
        ``times``, ``neigh_vals``, ``neigh_mask``, ``row_index`` ready
        to be batched (after a None-axis prepend) by the runner. The
        method returns None if no neighbours have any valid data in the
        window — the gap can't be filled.
        """
        t_start = pd.Timestamp(t_start)
        t_end = pd.Timestamp(t_end)
        dur = (t_end - t_start).total_seconds() / 60.0
        # Center a seq_len window on the gap.
        half = seq_len * self.cadence_minutes // 2
        center = t_start + (t_end - t_start) / 2
        win_start = (center - pd.Timedelta(minutes=half)).floor(
            f"{self.cadence_minutes}min")   # snap to cadence grid
        times = pd.date_range(win_start,
                              periods=seq_len,
                              freq=f"{self.cadence_minutes}min")

        # Pull values for this station and its neighbours.
        if station_id not in self.metadata.index:
            return None
        lat = self.metadata.loc[station_id, "latitude"]
        lon = self.metadata.loc[station_id, "longitude"]
        q = np.array([lat, lon * np.cos(np.deg2rad(lat))])
        k_eff = min(self.k + 1, len(self._station_ids))
        _, idx = self.tree.query(q, k=k_eff)
        idx = np.atleast_1d(idx)
        neighbours = [self._station_ids[i] for i in idx
                      if self._station_ids[i] != station_id][: self.k]

        # Read all variables for the central station + neighbours at the
        # window timestamps. Wide-pivot per station per variable.
        all_ids = [station_id] + neighbours
        df = (
            pl.scan_parquet(self.cache_path)
            .filter(
                (pl.col("station_id").is_in(all_ids))
                & (pl.col("time").is_in(_pl_utc_times(times)))
            )
            .collect()
        )
        if df.is_empty():
            return None
        variables = sorted(df["variable"].unique().to_list())
        V = len(variables)
        T = len(times)
        K = len(neighbours)

        # Central station arrays.
        values = np.full((V, T), np.nan, dtype=np.float32)
        mask = np.zeros((V, T), dtype=np.float32)
        target = np.zeros((V, T), dtype=np.float32)
        row_index = np.full((V, T), -1, dtype=np.int64)

        # Neighbour arrays.
        neigh_vals = np.zeros((V, T, K), dtype=np.float32)
        neigh_mask = np.zeros((V, T, K), dtype=np.float32)

        t_to_idx = {pd.Timestamp(t): i for i, t in enumerate(times)}
        v_to_idx = {v: i for i, v in enumerate(variables)}

        for r in df.iter_rows(named=True):
            ti = t_to_idx.get(pd.Timestamp(r["time"]))
            vi = v_to_idx.get(r["variable"])
            if ti is None or vi is None:
                continue
            val = r["value"]
            valid = r["is_valid"] and val is not None and np.isfinite(val)
            if r["station_id"] == station_id:
                if valid:
                    values[vi, ti] = float(val)
                    mask[vi, ti] = 1.0
                else:
                    target[vi, ti] = 1.0
            else:
                # Map neighbour id to column index.
                ki = neighbours.index(r["station_id"]) if r["station_id"] in neighbours else None
                if ki is not None and valid:
                    neigh_vals[vi, ti, ki] = float(val)
                    neigh_mask[vi, ti, ki] = 1.0
        # Replace NaNs in central station observations with zero +
        # mask=0 so the network input is always finite.
        values = np.where(np.isfinite(values), values, 0.0)
        return {
            "values": values, "mask": mask, "target": target,
            "times": times.to_numpy(), "neigh_vals": neigh_vals,
            "neigh_mask": neigh_mask, "row_index": row_index,
            "variables": variables,
        }


def build_neighbor_index(cfg) -> NeighborIndex:
    """Factory used by the CLI to construct a NeighborIndex from config."""
    from ..data.mesonet_loader import MesonetLoader
    loader = MesonetLoader(
        data_dir=Path(cfg.paths.mesonet_csv_dir),
        qc_cfg=cfg.qc,
    )
    metadata = loader.load_metadata()
    return NeighborIndex(
        cache_path=Path(cfg.paths.station_cache),
        metadata=metadata,
        k=cfg.features.k_neighbors,
        cadence_minutes=cfg.grid.dt_minutes,
    )
