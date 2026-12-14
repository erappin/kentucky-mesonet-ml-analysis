"""
station_covariates.py  (v2 -- adapted to the REAL data layout)
=====================

Per-station covariate sampling shared by the CSDI training-tensor
builder and the runtime gap-filling path. v2 reads what actually exists
on disk:

    data/cache/hrrr/covariate_hrrr.zarr   9 HRRR fields (d2m, dswrf,
                                          hpbl, q2m, sp, t2m, tcc,
                                          u10, v10), hourly, LCC 500 m
    data/static/static.zarr               aspect_cos, aspect_sin,
                                          elevation, slope

Channel layout (13 = 9 HRRR sorted + 4 static sorted; deterministic):

    0 d2m  1 dswrf  2 hpbl  3 q2m  4 sp  5 t2m  6 tcc  7 u10  8 v10
    9 aspect_cos  10 aspect_sin  11 elevation  12 slope

Handles three properties of the real data that v1 did not:
  * the cube's time axis is append-ordered -> sorted once at open;
  * nearest-in-time lookup via searchsorted with a 30-min tolerance;
  * tz-aware vs naive timestamps normalized to UTC-naive internally.

Public API unchanged from v1: StationCovariateSampler(.sample_station,
.sample_stations, .lookup_for), build_side_tensor, N_CHANNELS.
Suggested location: src/features/station_covariates.py (replace v1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

log = logging.getLogger(__name__)

HRRR_FIELDS = ["d2m", "dswrf", "hpbl", "q2m", "sp", "t2m", "tcc", "u10", "v10"]
STATIC_FIELDS = ["aspect_cos", "aspect_sin", "elevation", "slope"]
CHANNEL_NAMES = HRRR_FIELDS + STATIC_FIELDS
N_CHANNELS = len(CHANNEL_NAMES)                     # 13

TIME_TOLERANCE = np.timedelta64(30, "m")


def _to_naive_utc(times) -> np.ndarray:
    """Any datetime-like -> datetime64[ns] UTC-naive ndarray."""
    idx = pd.DatetimeIndex(pd.to_datetime(times))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.to_numpy(dtype="datetime64[ns]")


@dataclass
class StationCovariateSampler:
    """Sample HRRR + static covariates at each station's grid cell.

    Parameters
    ----------
    cube_path
        Consolidated HRRR covariate Zarr (covariate_hrrr.zarr).
    static_path
        Static-layers Zarr (static.zarr) on the identical grid.
    metadata
        DataFrame with station_id, latitude, longitude.
    """

    cube_path: Path
    static_path: Path
    metadata: pd.DataFrame
    crs: dict = field(default_factory=lambda: {
        "proj": "lcc", "lat_0": 38.5, "lon_0": -97.5,
        "lat_1": 38.5, "lat_2": 38.5, "R": 6371229,
    })

    _ds: Optional[xr.Dataset] = field(default=None, init=False)
    _static: Optional[xr.Dataset] = field(default=None, init=False)
    _tsorted: Optional[np.ndarray] = field(default=None, init=False)
    _torder: Optional[np.ndarray] = field(default=None, init=False)
    _iy: Dict[str, int] = field(default_factory=dict, init=False)
    _ix: Dict[str, int] = field(default_factory=dict, init=False)
    _static_vec: Dict[str, np.ndarray] = field(default_factory=dict, init=False)

    # ---------------------------------------------------------------- #
    def __post_init__(self) -> None:
        import pyproj
        self.cube_path = Path(self.cube_path)
        self.static_path = Path(self.static_path)

        self._ds = xr.open_zarr(self.cube_path)
        missing = [f for f in HRRR_FIELDS if f not in self._ds.data_vars]
        if missing:
            raise KeyError(f"cube lacks expected fields: {missing}")

        # Sorted view of the (append-ordered) time axis for searchsorted.
        traw = self._ds["time"].values.astype("datetime64[ns]")
        self._torder = np.argsort(traw, kind="stable")
        self._tsorted = traw[self._torder]
        log.info("cube time axis: %d steps, %s .. %s (sorted view built)",
                 len(traw), self._tsorted[0], self._tsorted[-1])

        self._static = xr.open_zarr(self.static_path)

        # Station -> grid indices once, via projected x/y nearest.
        proj = pyproj.Proj(self.crs)
        xs = self._ds["x"].values
        ys = self._ds["y"].values
        md = self.metadata.set_index("station_id") \
            if "station_id" in self.metadata.columns else self.metadata
        for sid, row in md.iterrows():
            sx, sy = proj(float(row["longitude"]), float(row["latitude"]))
            self._ix[str(sid)] = int(np.abs(xs - sx).argmin())
            self._iy[str(sid)] = int(np.abs(ys - sy).argmin())

        # Static channels: read the full (small) fields once, then index.
        for f in STATIC_FIELDS:
            if f in self._static.data_vars:
                self._static_vec[f] = self._static[f].values.astype(np.float32)
            else:
                log.warning("static.zarr lacks %s; channel will be NaN", f)

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()
        if self._static is not None:
            self._static.close()

    # ---------------------------------------------------------------- #
    #  Time mapping: requested times -> raw cube indices (or -1)        #
    # ---------------------------------------------------------------- #
    def _time_indices(self, times) -> np.ndarray:
        want = _to_naive_utc(times)
        pos = np.searchsorted(self._tsorted, want)
        pos = np.clip(pos, 0, len(self._tsorted) - 1)
        left = np.clip(pos - 1, 0, len(self._tsorted) - 1)
        dr = np.abs(self._tsorted[pos] - want)
        dl = np.abs(self._tsorted[left] - want)
        best = np.where(dl < dr, left, pos)
        dist = np.minimum(dl, dr)
        raw = self._torder[best].astype(np.int64)
        raw[dist > TIME_TOLERANCE] = -1
        return raw

    # ---------------------------------------------------------------- #
    #  THE shared sampling function                                     #
    # ---------------------------------------------------------------- #
    def sample_station(self, station_id: str, times) -> np.ndarray:
        """(C, T) covariates at one station's cell: nearest cell in
        space, nearest cube slice in time within 30 min, NaN otherwise.
        Single code path for training tensors AND runtime fills."""
        want = _to_naive_utc(times)
        T = len(want)
        out = np.full((N_CHANNELS, T), np.nan, dtype=np.float32)
        if station_id not in self._ix:
            log.warning("unknown station %s; all-NaN side info", station_id)
            return out
        iy, ix = self._iy[station_id], self._ix[station_id]

        ti = self._time_indices(want)
        ok = ti >= 0
        if ok.any():
            uniq, inv = np.unique(ti[ok], return_inverse=True)
            for c, f in enumerate(HRRR_FIELDS):
                # one dask-backed pointwise read per field over unique times
                vals = self._ds[f].isel(
                    time=xr.DataArray(uniq, dims="t"),
                ).isel(y=iy, x=ix).values.astype(np.float32)
                col = np.full(T, np.nan, dtype=np.float32)
                col[ok] = vals[inv]
                out[c] = col
        for j, f in enumerate(STATIC_FIELDS):
            if f in self._static_vec:
                out[len(HRRR_FIELDS) + j, :] = self._static_vec[f][iy, ix]
        return out

    def sample_stations(self, station_ids: Sequence[str], times) -> np.ndarray:
        """(n_stations, C, T). For MANY stations over a LONG axis this
        uses one vectorized pointwise read per field (each cube chunk
        touched once), which is what makes the full 2021-2025 tensor
        build tractable."""
        want = _to_naive_utc(times)
        S, T = len(station_ids), len(want)
        out = np.full((S, N_CHANNELS, T), np.nan, dtype=np.float32)

        known = [i for i, sid in enumerate(station_ids) if sid in self._ix]
        iys = xr.DataArray([self._iy[station_ids[i]] for i in known], dims="stn")
        ixs = xr.DataArray([self._ix[station_ids[i]] for i in known], dims="stn")

        ti = self._time_indices(want)
        ok = ti >= 0
        if ok.any() and known:
            uniq, inv = np.unique(ti[ok], return_inverse=True)
            tsel = xr.DataArray(uniq, dims="t")
            for c, f in enumerate(HRRR_FIELDS):
                log.info("  bulk read %s (%d times x %d stations)",
                         f, len(uniq), len(known))
                block = self._ds[f].isel(time=tsel, y=iys, x=ixs) \
                                   .values.astype(np.float32)   # (t, stn)
                for k, i in enumerate(known):
                    col = np.full(T, np.nan, dtype=np.float32)
                    col[ok] = block[inv, k]
                    out[i, c] = col
        for j, f in enumerate(STATIC_FIELDS):
            if f in self._static_vec:
                for i in known:
                    sid = station_ids[i]
                    out[i, len(HRRR_FIELDS) + j, :] = \
                        self._static_vec[f][self._iy[sid], self._ix[sid]]
        return out

    def lookup_for(self, station_id: str):
        """Bind a station: returns callable ``times -> (C, T)`` matching
        the runner's current 1-arg covariate_lookup signature."""
        def _lookup(times):
            return self.sample_station(station_id, times)
        return _lookup


# --------------------------------------------------------------------- #
def build_side_tensor(
    sampler: StationCovariateSampler,
    station_ids: Sequence[str],
    start,
    end,
    cadence_minutes: int = 60,
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """(n_stations, C, n_times) tensor for CSDIWindowDataset, on a
    regular ``cadence_minutes`` axis over [start, end] -- the SAME axis
    as the station cache (hourly), so window slicing lines up
    index-for-index with the observation windows. Uses the vectorized
    multi-station path (each cube chunk read once)."""
    times = pd.date_range(pd.Timestamp(start), pd.Timestamp(end),
                          freq=f"{cadence_minutes}min")
    log.info("side tensor: %d stations x %d ch x %d steps",
             len(station_ids), N_CHANNELS, len(times))
    side = sampler.sample_stations(list(station_ids), times)

    if out_path is not None:
        import os
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        np.savez_compressed(tmp, side=side,
                            station_ids=np.asarray(list(station_ids)),
                            times=times.tz_localize(None).to_numpy(
                                dtype="datetime64[ns]")
                            if times.tz is None else
                            times.tz_convert("UTC").tz_localize(None)
                            .to_numpy(dtype="datetime64[ns]"))
        os.replace(tmp, out_path)
        log.info("wrote %s", out_path)
    return side


# --------------------------------------------------------------------- #
#  Runtime drop-in for CovariateStack.colocate_to_stations (replace the
#  domain-mean stub; note station_id is now REQUIRED):
#
#     def colocate_to_stations(self, station_id: str, times) -> np.ndarray:
#         return self.sampler.sample_station(station_id, times)
#
#  runner.py one-liner at ~line 323:
#     side=covariate_lookup(row["station_id"], window["times"])[None],
#  with run_pipeline passing covariate_lookup=sampler.sample_station.
#
#  CADENCE NOTE: the QC'd station cache is HOURLY (verified: ALBN P_sta
#  at 00/01/02 UTC). All axes in this module default to 60-min. The
#  "288 = 24 h of 5-min" comment in CSDIConfig describes the raw
#  mesonet cadence, not this cache; choose seq_len for hourly data
#  (e.g. 72 = 3-day window) and update NeighborIndex(cadence_minutes=60)
#  so window_for builds hourly windows too -- its default is 5.
# --------------------------------------------------------------------- #
