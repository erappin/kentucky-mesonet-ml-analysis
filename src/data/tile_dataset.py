"""
tile_dataset.py
===============

Masked-observation tile dataset implementing METHODOLOGY.md §8.1.

Each example is a (time, tile) pair. A tile is a square crop of the
analysis grid. Inside the tile, a random subset of valid stations is
HIDDEN and rasterized as the supervision target; the remaining stations
are passed as conditioning tokens. KNN/IDW anchor features for the
covariate stack `x` are computed from the HELD-IN stations only, so the
held-out observations cannot leak through the input (the leakage guard
§8.1 requires).

Scope of this first version (Plan A — stations + terrain only):
    The covariate stack `x` is built from station-anchor + terrain +
    solar/time features (no satellite/HRRR yet). Channels:
        0: idw_prior            (normalized target-variable IDW estimate)
        1: knn_value_nearest    (nearest held-in station value)
        2: knn_dist_nearest     (km to nearest held-in station, scaled)
        3: knn_valid_count      (fraction of k slots filled)
        4: elevation            (z-scored)
        5: slope
        6: aspect_sin
        7: aspect_cos
        8: hod_sin              (broadcast over tile)
        9: hod_cos
       10: doy_sin
       11: doy_cos
       12: cos_sza              (cos solar zenith angle, computed from lat/lon/time)
    => in_channels = 13. Set models.unet.in_channels: 13 in config.

    When covariates are added later, append channels here and bump
    in_channels; nothing else changes.

Returns per __getitem__ (matches AttentionUNet.forward + masked_mse):
    x            : (C_in, H, W) float32
    station_xy   : (N, 2)  tile-centered metres
    station_elev : (N,)    z-scored
    station_value: (N,)    normalized held-in observations
    station_time : (N, 2)  (hod_sin, hod_cos)
    station_mask : (N,)    bool — True where a held-in station exists
    target       : (1, H, W) normalized held-out observations rasterized
    target_mask  : (1, H, W) 1.0 at held-out station cells, else 0.0
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset


def _decode_zarr_time(time_arr):
    """Decode a low-level zarr 'time' array to datetime64[ns].

    Handles both cases: already-datetime64 storage, or CF-encoded integers
    with a `units` attr like 'hours since 2024-07-01 00:00:00'. Done by hand
    because we read via plain zarr (no xarray CF decoding) to avoid pulling in
    dask's thread pool.
    """
    raw = np.asarray(time_arr[:])
    if np.issubdtype(raw.dtype, np.datetime64):
        return raw.astype("datetime64[ns]")
    attrs = dict(time_arr.attrs)
    units = attrs.get("units", "")
    if "since" in units:
        unit_word, _, since = units.partition(" since ")
        since = since.strip().replace("T", " ")
        # parse the epoch; tolerate trailing tz/extra tokens
        epoch = np.datetime64(since.split(".")[0].split("+")[0].strip())
        np_unit = {"days": "D", "hours": "h", "minutes": "m",
                   "seconds": "s"}.get(unit_word.strip(), "h")
        return (epoch + raw.astype(f"timedelta64[{np_unit}]")).astype("datetime64[ns]")
    # last resort: assume nanoseconds
    return raw.astype("datetime64[ns]")

log = logging.getLogger(__name__)


def solar_cos_zenith(lat_deg, lon_deg, when):
    """cos(solar zenith angle), clipped to [0,1] (0 = sun at/below horizon).

    Vectorized over lat_deg/lon_deg (numpy arrays, any shape) for a single UTC
    datetime64 `when`. Standard NOAA solar-position approximation; accurate to
    well under a degree, far more than enough for a covariate channel. No new
    data needed -- pure astronomy from lat/lon/time.
    """
    t = np.datetime64(when, "s")
    year_start = t.astype("datetime64[Y]")
    doy = (t.astype("datetime64[D]") - year_start).astype(int) + 1
    secs = (t - t.astype("datetime64[D]")) / np.timedelta64(1, "s")
    hour_utc = secs / 3600.0

    # fractional year (radians)
    gamma = 2.0 * np.pi / 365.0 * (doy - 1 + (hour_utc - 12.0) / 24.0)
    # equation of time (minutes) and solar declination (radians) -- NOAA approx
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma)
                       - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma)
                       - 0.040849 * np.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))

    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.asarray(lon_deg, dtype=np.float64)
    # true solar time (minutes) -> hour angle (degrees), lon east-positive
    time_offset = eqtime + 4.0 * lon
    tst = hour_utc * 60.0 + time_offset
    ha = np.deg2rad(tst / 4.0 - 180.0)
    cosz = (np.sin(lat) * np.sin(decl)
            + np.cos(lat) * np.cos(decl) * np.cos(ha))
    return np.clip(cosz, 0.0, 1.0)


# Clear-sky surface irradiance ~= S0 * tau * cos(zenith). Only the *shape*
# (diurnal/seasonal envelope) matters: the clear-sky-ratio target divides it
# out, so the constants cancel. tau is a bulk clear-day transmittance.
_SOLAR_CONSTANT = 1361.0
_CLEARSKY_TRANSMITTANCE = 0.75


def clearsky_ghi(lat_deg, lon_deg, when):
    """Approximate clear-sky global horizontal irradiance (W/m2).

    GHI_clear ~= S0 * tau * cos(zenith). Denominator of the clear-sky ratio so
    the learned target is the cloud transmission fraction (~[0,1], zero at
    night) rather than raw W/m2.
    """
    cosz = solar_cos_zenith(lat_deg, lon_deg, when)
    return _SOLAR_CONSTANT * _CLEARSKY_TRANSMITTANCE * cosz

# Short variable names as written in the station cache (see mesonet_loader SHORT_NAME).
# Map the canonical training name to the cache's short name.
CANON_TO_SHORT = {
    "air_temperature": "T", "dew_point": "Td", "relative_humidity": "RH",
    "station_pressure": "P_sta", "precip": "precip", "precip_5min": "precip",
    "solar_radiation": "swdn", "wind_speed_10m": "ws10",
    "wind_direction_10m": "wd10", "wind_gust_5min": "wgust",
    # Derived wind components: u/v are LINEAR (interpolate-safe), unlike the
    # circular wd10. Computed on the fly in _load_heavy from ws10 + wd10.
    # Train wind_u and wind_v as independent MSE targets; reconstruct
    # speed = sqrt(u^2+v^2) and direction = atan2 at eval/inference.
    "wind_u": "wind_u", "wind_v": "wind_v",
}
# variables that are derived (not a single column in the cache)
_DERIVED = {"wind_u", "wind_v"}

# §4.4 normalization family per variable.
_ZSCORE = {"T", "Td", "P_sta", "ws10", "wd10", "wgust", "wind_u", "wind_v"}
_UNIT   = {"RH"}        # scale to [0,1]
_LOG1PZ = {"precip"}    # log1p then z-score
_CSK    = {"swdn"}      # clear-sky ratio: divide by clear-sky GHI(lat,lon,t)


@dataclass
class TileDatasetConfig:
    variable: str = "air_temperature"      # canonical name; mapped to short
    tile: int = 256                        # tile side in cells (§8.1 default)
    k: int = 8                             # KNN anchors (config.features.k_neighbors)
    holdout_frac: float = 0.30             # fraction of in-tile stations hidden
    max_station_tokens: int = 64           # pad/truncate token set to this N
    idw_power: float = 2.0
    samples_per_epoch: int = 4000          # manifest length per epoch
    min_stations_in_tile: int = 4          # need enough to split in/out
    seed: int = 20260101
    use_hrrr: bool = False                  # add HRRR covariate channels
    mask_hrrr: bool = False                 # zero HRRR channels (validation-vs-HRRR guard, §3.2/§9.2)
    use_goes: bool = False                  # add GOES channels (swdn_proxy, cod, validity)
    mask_goes: bool = False                 # zero GOES channels (A/B baseline arm)


class TileDataset(Dataset):
    def __init__(
        self,
        cfg: TileDatasetConfig,
        grid,                              # src.utils.grid.GridSpec
        station_cache: str | Path,
        static_zarr: str | Path,
        times: np.ndarray,                 # 1-D datetime64 array of analysis hours
        norm_stats: Optional[dict] = None, # {"mean":, "std":} for the variable
        split: str = "train",
        hrrr_zarr: str | Path | None = None,  # data/cache/hrrr/covariate_hrrr.zarr
        goes_zarr: str | Path | None = None,  # data/cache/covariate_goes.zarr
    ):
        self.cfg = cfg
        self.grid = grid
        self.split = split
        self.short = CANON_TO_SHORT[cfg.variable]
        self.times = np.asarray(times, dtype="datetime64[ns]")
        self.rng = np.random.default_rng(cfg.seed + (0 if split == "train" else 1))
        # remember the source paths so DataLoader workers can rebuild the
        # heavy, unpicklable state (polars frame, terrain grids, time index)
        # instead of inheriting it through pickle (see __getstate__/__setstate__)
        self._station_cache = str(station_cache)
        self._static_zarr = str(static_zarr)

        # --- HRRR covariate cube metadata (lightweight; kept across pickle) ---
        self._hrrr_path = None
        self._hrrr = None                  # opened lazily inside each worker
        self._hrrr_cache = OrderedDict()
        self._hrrr_cache_max = 8           # most-recent timesteps kept in RAM
        self.hrrr_fields = ["t2m", "d2m", "sp", "u10", "v10",
                            "tcc", "dswrf", "q2m", "hpbl"]
        if cfg.use_hrrr and hrrr_zarr is not None:
            import zarr
            self._hrrr_path = str(hrrr_zarr)
            # Read metadata + norm stats with low-level zarr (numpy out, no
            # xarray/dask). dask's threaded scheduler would otherwise spin up
            # a global ThreadPoolExecutor that deadlocks forked DataLoader
            # workers and breaks spawn-pickling. Plain zarr opens no executor.
            _g = zarr.open(self._hrrr_path, mode="r")
            self._hrrr_times = _decode_zarr_time(_g["time"])
            self._hrrr_tset = {np.datetime64(t, "ns"): i
                               for i, t in enumerate(self._hrrr_times)}
            self._hrrr_norm = {}
            n_t = len(self._hrrr_times)
            sample_idx = np.linspace(0, n_t - 1, min(n_t, 48)).astype(int)
            for f in self.hrrr_fields:
                vals = np.asarray(_g[f][sample_idx]).astype(np.float64)
                self._hrrr_norm[f] = (float(np.nanmean(vals)),
                                      float(np.nanstd(vals) + 1e-6))
            log.info("HRRR covariates enabled: %d fields, %d hours in cube.",
                     len(self.hrrr_fields), n_t)

        # --- GOES covariate cube metadata (5d; mirrors the HRRR block) ---
        self._goes_path = None
        self._goes = None                  # opened lazily inside each worker
        self._goes_cache = OrderedDict()
        self._goes_cache_max = 8
        self.goes_fields = ["swdn_proxy", "cod"]
        if cfg.use_goes and goes_zarr is not None:
            import zarr as _z2
            self._goes_path = str(goes_zarr)
            _g2 = _z2.open(self._goes_path, mode="r")
            self._goes_times = _decode_zarr_time(_g2["time"])
            self._goes_tset = {np.datetime64(t, "ns"): i
                               for i, t in enumerate(self._goes_times)}
            self._goes_norm = {}
            n_t2 = len(self._goes_times)
            samp2 = np.linspace(0, n_t2 - 1, min(n_t2, 48)).astype(int)
            for f in self.goes_fields:
                vals = np.asarray(_g2[f][samp2]).astype(np.float64)
                if f == "cod":
                    vals = np.log1p(np.clip(vals, 0.0, None))
                self._goes_norm[f] = (float(np.nanmean(vals)),
                                      float(np.nanstd(vals) + 1e-6))
            log.info("GOES covariates enabled: %s + validity, %d hours in cube.",
                     self.goes_fields, n_t2)

        # --- heavy, rebuildable state: obs, station coords, terrain, indices.
        # Loaded here AND re-loaded per DataLoader worker (see __setstate__),
        # so the worker never inherits the unpicklable polars frame / big
        # arrays through pickle. norm stats are computed once and preserved
        # across the pickle (passed in for val to avoid train/val leakage).
        self._norm_override = norm_stats
        self._load_heavy()

    # ------------------------------------------------------------------ #
    def _load_heavy(self):
        """Build the large in-memory state from disk. Idempotent: called from
        __init__ and again inside each DataLoader worker after unpickling."""
        cfg = self.cfg
        # station observations for this variable
        if self.short in _DERIVED:
            # wind_u / wind_v: join ws10 (speed) + wd10 (direction, degrees FROM
            # which the wind blows, clockwise from north) and compute the linear
            # component. Meteorological convention:
            #   u (eastward)  = -speed * sin(dir)
            #   v (northward) = -speed * cos(dir)
            lf = pl.scan_parquet(self._station_cache).filter(pl.col("is_valid"))
            spd = (lf.filter(pl.col("variable") == "ws10")
                     .select(["station_id", "time", pl.col("value").alias("spd")]))
            drc = (lf.filter(pl.col("variable") == "wd10")
                     .select(["station_id", "time", pl.col("value").alias("dir")]))
            j = spd.join(drc, on=["station_id", "time"], how="inner")
            rad = (np.pi / 180.0)
            if self.short == "wind_u":
                comp = (-pl.col("spd") * (pl.col("dir") * rad).sin()).alias("value")
            else:  # wind_v
                comp = (-pl.col("spd") * (pl.col("dir") * rad).cos()).alias("value")
            self.obs = j.select(["station_id", "time", comp]).collect()
        else:
            lf = pl.scan_parquet(self._station_cache).filter(
                (pl.col("variable") == self.short) & (pl.col("is_valid"))
            ).select(["station_id", "time", "value"])
            self.obs = lf.collect()
        if len(self.obs) == 0:
            raise RuntimeError(f"No valid '{self.short}' observations in cache.")

        # station metadata: id -> (x, y, elev_m)
        self._load_station_xy(self._station_cache)

        # static terrain on grid (eager numpy, no dask pool)
        import xarray as xr
        st = xr.open_zarr(self._static_zarr, chunks=None)
        self.elev_grid = st["elevation"].values.astype(np.float32)      # (ny, nx)
        self.slope = st["slope"].values.astype(np.float32)
        self.asp_sin = st["aspect_sin"].values.astype(np.float32)
        self.asp_cos = st["aspect_cos"].values.astype(np.float32)
        self._elev_mean = float(np.nanmean(self.elev_grid))
        self._elev_std = float(np.nanstd(self.elev_grid) + 1e-6)

        # normalization (preserve an override across pickle; else compute once)
        self.norm = getattr(self, "norm", None) or self._norm_override or self._compute_norm_stats()

        # per-time station availability + sample manifest
        self._build_time_index()
        self._build_manifest()

    # ------------------------------------------------------------------ #
    def _load_station_xy(self, station_cache):
        # Metadata parquet doesn't carry lat/lon; pull from the loader's
        # metadata via the _metadata sidecar next to the CSVs.
        root = Path(station_cache).resolve().parents[2]  # .../mesonet_interpolation
        meta_csv = root / "KYmesDATAnew" / "_metadata" / "stations.csv"
        import pandas as pd
        md = pd.read_csv(meta_csv)
        ren = {c: c.strip().lower().replace(" ", "") for c in md.columns}
        md = md.rename(columns=ren)
        sid = "stid" if "stid" in md.columns else ("station_id" if "station_id" in md.columns else md.columns[0])
        lat = md["lat"].to_numpy(float)
        lon = md["lon"].to_numpy(float)
        elev_ft_col = next((c for c in md.columns if "elev" in c), None)
        elev_m = md[elev_ft_col].to_numpy(float) * 0.3048 if elev_ft_col else np.zeros(len(md))
        xs, ys = self.grid.lonlat_to_xy(lon, lat)
        self.sta_xy = {str(s): (float(x), float(y))
                       for s, x, y in zip(md[sid], xs, ys)}
        self.sta_lonlat = {str(s): (float(lo), float(la))
                           for s, lo, la in zip(md[sid], lon, lat)}
        self.sta_elev = {str(s): float(e) for s, e in zip(md[sid], elev_m)}
        log.info("Loaded coordinates for %d stations.", len(self.sta_xy))

    def _compute_norm_stats(self) -> dict:
        v = self.obs["value"].to_numpy().astype(np.float64)
        if self.short in _LOG1PZ:
            v = np.log1p(np.clip(v, 0, None))
            return {"kind": "log1pz", "mean": float(np.mean(v)), "std": float(np.std(v) + 1e-6)}
        if self.short in _UNIT:
            return {"kind": "unit", "mean": 0.0, "std": 100.0}  # %/100
        if self.short in _CSK:
            # clear-sky ratio is already ~[0,1]; no global stats needed. The
            # per-point denominator (clear-sky GHI) is supplied at call time.
            return {"kind": "csk", "mean": 0.0, "std": 1.0}
        return {"kind": "z", "mean": float(np.mean(v)), "std": float(np.std(v) + 1e-6)}

    def _normalize(self, v: np.ndarray, lon=None, lat=None, when=None) -> np.ndarray:
        k = self.norm["kind"]
        if k == "log1pz":
            return (np.log1p(np.clip(v, 0, None)) - self.norm["mean"]) / self.norm["std"]
        if k == "unit":
            return v / 100.0
        if k == "csk":
            # clear-sky ratio = observed GHI / clear-sky GHI(lat,lon,t), clipped.
            # Requires per-point coords + time; if absent (shouldn't happen for
            # swdn) fall back to a benign scale so we never silently mis-train.
            if lon is None or lat is None or when is None:
                return np.clip(np.asarray(v, np.float64) / 1000.0, 0.0, 1.5)
            ghi = clearsky_ghi(lat, lon, when)
            # floor the denominator so night (ghi~0) maps observed~0 -> 0, not inf
            ratio = np.asarray(v, np.float64) / np.maximum(ghi, 20.0)
            return np.clip(ratio, 0.0, 1.5).astype(np.float64)
        return (v - self.norm["mean"]) / self.norm["std"]

    def _denormalize(self, vn: np.ndarray, lon=None, lat=None, when=None) -> np.ndarray:
        """Inverse of _normalize, for turning model outputs back to physical
        units at evaluation. Only the families the evaluator needs are covered;
        csk requires the same per-point clear-sky GHI used in the forward map."""
        k = self.norm["kind"]
        if k == "log1pz":
            return np.expm1(vn * self.norm["std"] + self.norm["mean"])
        if k == "unit":
            return vn * 100.0
        if k == "csk":
            if lon is None or lat is None or when is None:
                return np.asarray(vn, np.float64) * 1000.0
            ghi = clearsky_ghi(lat, lon, when)
            return np.asarray(vn, np.float64) * np.maximum(ghi, 20.0)
        return vn * self.norm["std"] + self.norm["mean"]

    def _build_time_index(self):
        # map each analysis hour -> arrays of (station_id, value) valid then
        obs = self.obs.with_columns(pl.col("time").cast(pl.Datetime("ns")))
        self._by_time = {}
        # group once
        for t, grp in obs.group_by("time"):
            tt = np.datetime64(t[0], "ns")
            ids = grp["station_id"].to_list()
            vals = grp["value"].to_numpy().astype(np.float32)
            # keep only stations we have coordinates for
            keep = [(s, v) for s, v in zip(ids, vals) if s in self.sta_xy]
            if len(keep) >= self.cfg.min_stations_in_tile:
                self._by_time[tt] = keep
        self._valid_times = np.array(sorted(self._by_time.keys()), dtype="datetime64[ns]")
        # restrict to requested split times
        sel = np.intersect1d(self._valid_times, self.times)
        if len(sel) == 0:
            # times provided may be hourly naive; match by value
            sel = self._valid_times
        self._usable_times = sel
        log.info("%s: %d usable analysis hours with >=%d stations.",
                 self.split, len(self._usable_times), self.cfg.min_stations_in_tile)

    def _build_manifest(self):
        ny, nx = self.grid.shape
        T = self.cfg.tile
        n = self.cfg.samples_per_epoch
        # station-count-weighted tile sampling (§8.1): pick a time, then a
        # tile centered near a random in-domain station so anchors exist.
        self._manifest = []
        if len(self._usable_times) == 0:
            raise RuntimeError(f"{self.split}: no usable times to sample tiles from.")
        for _ in range(n):
            t = self._usable_times[self.rng.integers(len(self._usable_times))]
            keep = self._by_time[t]
            # center tile on a random station with coords, jittered
            sid = keep[self.rng.integers(len(keep))][0]
            sx, sy = self.sta_xy[sid]
            r, c = self.grid.lonlat_to_indices(
                *self.grid.xy_to_lonlat(np.array([sx]), np.array([sy])))
            r = int(r[0]); c = int(c[0])
            jitter = T // 4
            r0 = int(np.clip(r - T // 2 + self.rng.integers(-jitter, jitter + 1), 0, max(0, ny - T)))
            c0 = int(np.clip(c - T // 2 + self.rng.integers(-jitter, jitter + 1), 0, max(0, nx - T)))
            self._manifest.append((t, r0, c0))

    # ------------------------------------------------------------------ #
    def __len__(self):
        return len(self._manifest)

    def __getitem__(self, i):
        t, r0, c0 = self._manifest[i]
        T = self.cfg.tile
        ny, nx = self.grid.shape
        r1, c1 = min(r0 + T, ny), min(c0 + T, nx)
        Hh, Ww = r1 - r0, c1 - c0

        # ----- stations inside this tile -----
        keep = self._by_time[t]
        x_coords = self.grid.x_coords
        y_coords = self.grid.y_coords
        x0m, x1m = x_coords[c0], x_coords[c1 - 1]
        y0m, y1m = y_coords[r0], y_coords[r1 - 1]
        in_tile = []
        for sid, val in keep:
            sx, sy = self.sta_xy[sid]
            if x0m <= sx <= x1m and y0m <= sy <= y1m:
                in_tile.append((sid, val, sx, sy))

        # split held-in / held-out (§8.1)
        idx = np.arange(len(in_tile))
        self.rng.shuffle(idx)
        n_out = max(1, int(round(len(in_tile) * self.cfg.holdout_frac))) if len(in_tile) >= 2 else 0
        out_idx = set(idx[:n_out].tolist())
        held_in = [in_tile[j] for j in idx[n_out:]]
        held_out = [in_tile[j] for j in idx[:n_out]]

        tile_cx = 0.5 * (x0m + x1m)
        tile_cy = 0.5 * (y0m + y1m)

        # ----- station tokens from held-in only -----
        N = self.cfg.max_station_tokens
        s_xy = np.zeros((N, 2), np.float32)
        s_elev = np.zeros((N,), np.float32)
        s_val = np.zeros((N,), np.float32)
        s_time = np.zeros((N, 2), np.float32)
        s_mask = np.zeros((N,), bool)
        hod = (t.astype("datetime64[h]").astype(int) % 24)
        hod_sin, hod_cos = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)
        # Coordinates feed the StationEmbedder MLP, so put them on an O(1)
        # scale: tile-centered metres / tile-half-width => ~[-1, 1] across
        # the tile. (Raw metres would be ±64 km and blow up the MLP.)
        half_w = 0.5 * self.cfg.tile * self.grid.dx
        for j, (sid, val, sx, sy) in enumerate(held_in[:N]):
            s_xy[j] = [(sx - tile_cx) / half_w, (sy - tile_cy) / half_w]
            s_elev[j] = (self.sta_elev.get(sid, 0.0) - self._elev_mean) / self._elev_std
            lo, la = self.sta_lonlat.get(sid, (None, None))
            s_val[j] = self._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
            s_time[j] = [hod_sin, hod_cos]
            s_mask[j] = True

        # ----- covariate stack x (terrain + anchor + solar/time) -----
        x = self._build_x(t, r0, r1, c0, c1, held_in, hod_sin, hod_cos)

        # pad spatial dims to full tile if at domain edge
        C = x.shape[0]
        if (Hh, Ww) != (T, T):
            xp = np.zeros((C, T, T), np.float32); xp[:, :Hh, :Ww] = x; x = xp

        # ----- target: held-out stations rasterized -----
        target = np.zeros((1, T, T), np.float32)
        tmask = np.zeros((1, T, T), np.float32)
        for sid, val, sx, sy in held_out:
            cc = int(np.floor((sx - x_coords[c0]) / self.grid.dx))
            rr = int(np.floor((sy - y_coords[r0]) / self.grid.dx))
            if 0 <= rr < T and 0 <= cc < T:
                lo, la = self.sta_lonlat.get(sid, (None, None))
                target[0, rr, cc] = self._normalize(np.array([val]), lon=lo, lat=la, when=t)[0]
                tmask[0, rr, cc] = 1.0

        return {
            "x": torch.from_numpy(x),
            "station_xy": torch.from_numpy(s_xy),
            "station_elev": torch.from_numpy(s_elev),
            "station_value": torch.from_numpy(s_val),
            "station_time": torch.from_numpy(s_time),
            "station_mask": torch.from_numpy(s_mask),
            "target": torch.from_numpy(target),
            "target_mask": torch.from_numpy(tmask),
        }

    # ------------------------------------------------------------------ #
    def _build_x(self, t, r0, r1, c0, c1, held_in, hod_sin, hod_cos):
        T = self.cfg.tile
        Hh, Ww = r1 - r0, c1 - c0
        xs = self.grid.x_coords[c0:c1]
        ys = self.grid.y_coords[r0:r1]
        XX, YY = np.meshgrid(xs, ys)
        cell_xy = np.stack([XX.ravel(), YY.ravel()], axis=1)

        # IDW + KNN from held-in stations only (leakage guard)
        if held_in:
            sxy = np.array([[sx, sy] for _, _, sx, sy in held_in], np.float64)
            svals = np.array([v for _, v, _, _ in held_in], np.float64)
            # per-station lon/lat for clear-sky-ratio normalization (csk); for
            # all other families these are ignored by _normalize.
            slon = np.array([self.sta_lonlat.get(sid, (np.nan, np.nan))[0]
                             for sid, _, _, _ in held_in], np.float64)
            slat = np.array([self.sta_lonlat.get(sid, (np.nan, np.nan))[1]
                             for sid, _, _, _ in held_in], np.float64)
            sval = self._normalize(svals, lon=slon, lat=slat, when=t)
            tree = cKDTree(sxy)
            kk = min(self.cfg.k, len(held_in))
            dist, idx = tree.query(cell_xy, k=kk)
            if kk == 1:
                dist = dist[:, None]; idx = idx[:, None]
            w = 1.0 / np.maximum(dist, 1.0) ** self.cfg.idw_power
            idw = (w * sval[idx]).sum(1) / w.sum(1)
            knn_val_near = sval[idx[:, 0]]
            # Distance -> bounded proximity in [0,1] via exp decay on a
            # characteristic length (50 km ~ KY station spacing). 0 = far,
            # 1 = co-located. Keeps the channel on the same O(1) scale as
            # the normalized value channels so the network sees no single
            # blown-up input.
            knn_dist_near = np.exp(-dist[:, 0] / 50_000.0).astype(np.float32)
            knn_count = np.full(cell_xy.shape[0], kk / self.cfg.k, np.float32)
        else:
            idw = np.zeros(cell_xy.shape[0], np.float32)
            knn_val_near = np.zeros_like(idw)
            knn_dist_near = np.zeros_like(idw)  # 0 proximity = no anchor
            knn_count = np.zeros_like(idw)

        def rs(a): return a.reshape(Hh, Ww).astype(np.float32)
        elev = (self.elev_grid[r0:r1, c0:c1] - self._elev_mean) / self._elev_std

        # day-of-year encodings
        doy = (t.astype("datetime64[D]") - t.astype("datetime64[Y]")).astype(int)
        doy_sin, doy_cos = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        ones = np.ones((Hh, Ww), np.float32)

        # cos(solar zenith) over the tile cells -- real astronomy, not a
        # placeholder. Gives the network an explicit "sun up/down + how high"
        # signal (channel 12), critical for solar and a free prior elsewhere.
        cell_lon, cell_lat = self.grid.xy_to_lonlat(XX.ravel(), YY.ravel())
        cos_sza = solar_cos_zenith(cell_lat, cell_lon, t).reshape(Hh, Ww).astype(np.float32)

        chans = [
            rs(idw), rs(knn_val_near), rs(knn_dist_near), rs(knn_count),
            elev.astype(np.float32),
            self.slope[r0:r1, c0:c1], self.asp_sin[r0:r1, c0:c1], self.asp_cos[r0:r1, c0:c1],
            ones * np.float32(hod_sin), ones * np.float32(hod_cos),
            ones * np.float32(doy_sin), ones * np.float32(doy_cos),
            cos_sza,                  # channel 12: cos(solar zenith angle)
        ]

        # --- HRRR covariate channels (§3) + IDW residual against HRRR ---
        if self.cfg.use_hrrr and self._hrrr_path is not None:
            hrrr_chans, hrrr_t2m_tile = self._hrrr_tile(t, r0, r1, c0, c1, Hh, Ww)
            if self.cfg.mask_hrrr:
                # §3.2/§9.2 guard: when HRRR is the validation target, zero it.
                hrrr_chans = [np.zeros((Hh, Ww), np.float32) for _ in hrrr_chans]
                idw_resid = np.zeros((Hh, Ww), np.float32)
            else:
                # IDW residual: station IDW prior minus HRRR's own field for
                # this variable, in normalized units. build_feature_block uses
                # the same idea (extras["idw_residual_hrrr"]). For temperature
                # the matching HRRR field is t2m; for other variables we map
                # below, falling back to a zero residual if unmapped.
                idw_resid = (rs(idw) - hrrr_t2m_tile).astype(np.float32) \
                    if hrrr_t2m_tile is not None else np.zeros((Hh, Ww), np.float32)
            chans.extend(hrrr_chans)
            chans.append(idw_resid)

        # --- GOES covariate channels (5d): proxy, cod, validity ---
        if self.cfg.use_goes:
            goes_chans = self._goes_tile(t, r0, r1, c0, c1, Hh, Ww)
            if self.cfg.mask_goes:
                goes_chans = [np.zeros((Hh, Ww), np.float32)
                              for _ in goes_chans]
            chans.extend(goes_chans)

        return np.stack(chans, 0)

    # ------------------------------------------------------------------ #
    def _hrrr_field_for_variable(self):
        """Map the target variable to its matching HRRR field for the residual."""
        return {"air_temperature": "t2m", "dew_point": "d2m",
                "station_pressure": "sp",
                "wind_u": "u10", "wind_v": "v10"}.get(self.cfg.variable, None)

    @property
    def hrrr(self):
        """Lazily open the HRRR store as a low-level zarr group in THIS process.

        Uses the zarr library directly (not xarray/dask): a DirectoryStore
        opens no ThreadPoolExecutor, so nothing persistent attaches to the
        process. This is what makes the dataset safe to fork AND to pickle to
        spawn workers. Cached per-process; rebuilt in each worker.
        """
        if self._hrrr_path is None:
            return None
        if self._hrrr is None:
            import zarr
            self._hrrr = zarr.open(self._hrrr_path, mode="r")
        return self._hrrr

    def __getstate__(self):
        # Pickle only the lightweight, picklable state. Drop the polars frame,
        # terrain grids, time index, manifest, open HRRR handle, and array
        # cache — all rebuilt from disk in the worker via __setstate__. This is
        # what makes spawn/fork DataLoader workers fast to start and free of the
        # pickle-truncation hang that a polars DataFrame causes.
        drop = {"obs", "elev_grid", "slope", "asp_sin", "asp_cos",
                "_by_time", "_valid_times", "_usable_times", "_manifest",
                "_hrrr", "_hrrr_cache", "_goes", "_goes_cache",
                "sta_xy", "sta_elev"}
        return {k: v for k, v in self.__dict__.items() if k not in drop}

    def __setstate__(self, state):
        self.__dict__.update(state)
        # reopen-per-worker handles / caches
        self._hrrr = None
        self._hrrr_cache = OrderedDict()
        self._goes = None
        self._goes_cache = OrderedDict()
        # give each DataLoader worker an independent RNG stream so the random
        # held-in/held-out splits in __getitem__ differ across workers (they
        # all unpickle from the same parent rng state otherwise).
        try:
            import torch.utils.data as _tud
            info = _tud.get_worker_info()
            if info is not None:
                self.rng = np.random.default_rng(self.cfg.seed + 1000 + info.id)
        except Exception:
            pass
        # rebuild the heavy state from disk in THIS worker process
        self._load_heavy()

    def _hrrr_timestep(self, ti):
        """Return {field: full (ny,nx) float32 array} for time index ti, cached.

        Reads ALL 9 fields for one timestep in a single pass via low-level
        zarr (numpy out, no dask graph) and caches them (small LRU). Stations
        in the same hour share the timestep, so this collapses ~8 reads/hour
        to 1, and the cached values are plain numpy (fork- and pickle-safe).
        """
        cache = self._hrrr_cache
        if ti in cache:
            cache.move_to_end(ti)
            return cache[ti]
        g = self.hrrr
        fields = {f: np.asarray(g[f][ti]).astype(np.float32)
                  for f in self.hrrr_fields}
        cache[ti] = fields
        while len(cache) > self._hrrr_cache_max:
            cache.popitem(last=False)
        return fields

    @property
    def goes(self):
        if self._goes is None and self._goes_path is not None:
            import zarr as _z2
            self._goes = _z2.open(self._goes_path, mode="r")
        return self._goes

    def _goes_timestep(self, ti):
        """{field: full-grid float32} + validity for GOES time index ti (LRU)."""
        cache = self._goes_cache
        if ti in cache:
            cache.move_to_end(ti)
            return cache[ti]
        g = self.goes
        out = {f: np.asarray(g[f][ti]).astype(np.float32)
               for f in self.goes_fields}
        out["_valid"] = np.asarray(g["swdn_proxy_valid"][ti]).astype(np.float32)
        cache[ti] = out
        while len(cache) > self._goes_cache_max:
            cache.popitem(last=False)
        return out

    def _goes_tile(self, t, r0, r1, c0, c1, Hh, Ww):
        """Three tiles: z-scored swdn_proxy, z-scored log1p(cod), validity.

        Missing hour or missing pixels -> zeros with validity 0 (dead
        channels, constant channel count; the model reads validity)."""
        zeros = [np.zeros((Hh, Ww), np.float32) for _ in range(3)]
        if self._goes_path is None:
            return zeros
        ti = self._goes_tset.get(np.datetime64(t, "ns"))
        if ti is None:
            return zeros
        fields = self._goes_timestep(ti)
        out = []
        for f in self.goes_fields:
            a = fields[f][r0:r1, c0:c1].astype(np.float32)
            if f == "cod":
                a = np.log1p(np.clip(a, 0.0, None))
            m, s = self._goes_norm[f]
            a = (a - m) / s
            out.append(np.nan_to_num(a, nan=0.0))
        out.append(fields["_valid"][r0:r1, c0:c1].astype(np.float32))
        return out

    def _hrrr_tile(self, t, r0, r1, c0, c1, Hh, Ww):
        """Return (list of 9 z-scored HRRR field tiles, normalized-match-field tile).

        The second return value is the HRRR field that matches the target
        variable (z-scored into the SAME space as the station IDW), used to
        form idw_residual_hrrr. None if the variable has no direct HRRR match.
        """
        tkey = np.datetime64(t, "ns")
        zeros = [np.zeros((Hh, Ww), np.float32) for _ in self.hrrr_fields]
        ti = self._hrrr_tset.get(tkey)
        if ti is None:
            return zeros, None  # hour not in cube -> dead channels (still 23 total)

        full = self._hrrr_timestep(ti)        # cached full fields for this hour
        match_field = self._hrrr_field_for_variable()
        match_tile = None
        out = []
        for f in self.hrrr_fields:
            raw = full[f][r0:r1, c0:c1]        # pure in-memory slice
            mu, sd = self._hrrr_norm[f]
            z = ((raw - mu) / sd).astype(np.float32)
            out.append(z)
            if f == match_field:
                # express HRRR's matching field in the TARGET variable's
                # normalized space so the residual is apples-to-apples.
                # t2m/d2m are Kelvin -> subtract 273.15 to match station degC.
                # sp is Pascals -> divide by 100 to match station P_sta (hPa).
                phys = raw.astype(np.float64)
                if f in ("t2m", "d2m"):
                    phys = phys - 273.15
                elif f == "sp":
                    phys = phys / 100.0
                match_tile = self._normalize(phys).astype(np.float32)
        return out, match_tile
