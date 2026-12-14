"""
station_covariates.py
=====================

Per-station covariate sampling shared by BOTH the CSDI training-tensor
builder and the runtime gap-filling path. One sampling function feeds
both, so train-time and fill-time conditioning are identical by
construction (this replaces the domain-mean stub in
CovariateStack.colocate_to_stations, which averaged every channel over
the whole grid and fed the same vector to every station).

Suggested location: src/features/station_covariates.py

Integration (three touch points, see INTEGRATION NOTES at bottom):
  1. Training: build the (n_stations, C, T) tensor for CSDIWindowDataset
     with ``build_side_tensor`` (cache it to .npz; it is reused every epoch).
  2. Runtime: construct one ``StationCovariateSampler`` and pass
     ``sampler.lookup_for(station_id)`` -- or patch the runner to pass
     station_id (one-line change, shown below).
  3. Delete / deprecate CovariateStack.colocate_to_stations.

Channel layout, time tolerance (nearest within 30 min), and NaN policy
for missing sources deliberately mirror CovariateStack.at_time so the
two paths cannot drift.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr

log = logging.getLogger(__name__)

# --------------------------------------------------------------------- #
#  Channel map -- MUST stay identical to CovariateStack._channel_for.   #
#  Single source of truth here; import it from satellite_loader if you  #
#  prefer, but do not let two copies diverge.                           #
# --------------------------------------------------------------------- #
CHANNEL_FOR_STEM: Dict[str, int] = {
    "hrrr_t2m": 0, "hrrr_td2m": 1, "hrrr_psfc": 2,
    "hrrr_u10": 3, "hrrr_v10": 4, "hrrr_swdn": 5,
    "goes_ch13": 6, "goes_ch02": 7,
    "imerg": 8,
    "modis_lst_day": 9, "modis_lst_night": 10,
    "smap_sm": 11, "srtm_dem": 12, "nlcd": 13,
    "clearsky_ghi": 14, "solar_zenith": 15,
}
N_CHANNELS = 16

# Sources with no time coordinate (broadcast across the window).
STATIC_STEMS = {"srtm_dem", "nlcd"}

TIME_TOLERANCE = np.timedelta64(30, "m")   # matches at_time's 30-min nearest


@dataclass
class StationCovariateSampler:
    """Sample every covariate channel at each station's grid cell.

    Parameters
    ----------
    cache_root
        Directory of per-source Zarr caches (one ``<stem>.zarr`` each),
        already on the analysis grid with projected ``x`` / ``y`` coords.
    metadata
        DataFrame with columns ``station_id``, ``latitude``, ``longitude``.
    crs
        pyproj-compatible dict for the analysis grid's Lambert projection
        (default: the project's HRRR-matching LCC).
    """

    cache_root: Path
    metadata: pd.DataFrame
    crs: dict = field(default_factory=lambda: {
        "proj": "lcc", "lat_0": 38.5, "lon_0": -97.5,
        "lat_1": 38.5, "lat_2": 38.5, "R": 6371229,
    })

    # internals
    _xy: Dict[str, tuple] = field(default_factory=dict, init=False)
    _dsets: Dict[str, Optional[xr.Dataset]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        import pyproj
        proj = pyproj.Proj(self.crs)
        md = self.metadata.set_index("station_id") \
            if "station_id" in self.metadata.columns else self.metadata
        for sid, row in md.iterrows():
            x, y = proj(float(row["longitude"]), float(row["latitude"]))
            self._xy[str(sid)] = (x, y)
        self.cache_root = Path(self.cache_root)

    # ---------------------------------------------------------------- #
    #  Zarr handles (opened once, reused; avoids the fd-leak pattern)  #
    # ---------------------------------------------------------------- #
    def _dataset(self, stem: str) -> Optional[xr.Dataset]:
        if stem not in self._dsets:
            path = self.cache_root / f"{stem}.zarr"
            if not path.exists():
                self._dsets[stem] = None
            else:
                try:
                    self._dsets[stem] = xr.open_zarr(path, consolidated=True)
                except (KeyError, ValueError):        # unconsolidated cache
                    self._dsets[stem] = xr.open_zarr(path, consolidated=False)
        return self._dsets[stem]

    def close(self) -> None:
        for ds in self._dsets.values():
            if ds is not None:
                ds.close()
        self._dsets.clear()

    # ---------------------------------------------------------------- #
    #  THE shared sampling function                                    #
    # ---------------------------------------------------------------- #
    def sample_station(self, station_id: str, times) -> np.ndarray:
        """Return a ``(C, T)`` covariate array at one station's grid cell.

        Nearest cell in space (exact via the cache's own x/y coords);
        nearest slice in time within 30 min; NaN where a source or
        timestep is missing. This is the single code path used by both
        training-tensor construction and runtime gap filling.
        """
        times = pd.to_datetime(times)
        T = len(times)
        out = np.full((N_CHANNELS, T), np.nan, dtype=np.float32)

        if station_id not in self._xy:
            log.warning("Unknown station_id %s; returning all-NaN side info", station_id)
            return out
        x0, y0 = self._xy[station_id]
        tvals = times.to_numpy(dtype="datetime64[ns]")

        for stem, ch in CHANNEL_FOR_STEM.items():
            ds = self._dataset(stem)
            if ds is None:
                continue
            try:
                var = list(ds.data_vars)[0]
                cell = ds[var].sel(x=x0, y=y0, method="nearest")
                if stem in STATIC_STEMS or "time" not in cell.dims:
                    out[ch, :] = np.float32(cell.values)          # broadcast
                    continue
                series = cell.reindex(
                    time=tvals, method="nearest", tolerance=TIME_TOLERANCE,
                )
                out[ch, :] = series.values.astype(np.float32)
            except (KeyError, ValueError, FileNotFoundError) as e:
                log.debug("Skipping %s for station %s: %s", stem, station_id, e)
        return out

    # Convenience: multi-station stack.
    def sample_stations(self, station_ids: Sequence[str], times) -> np.ndarray:
        """Return ``(n_stations, C, T)`` for a list of stations."""
        arrs = [self.sample_station(sid, times) for sid in station_ids]
        return np.stack(arrs, axis=0)

    # Runtime adapter matching the runner's current 1-arg call signature.
    def lookup_for(self, station_id: str):
        """Bind a station: returns callable ``times -> (C, T)``.

        Lets the runner keep ``covariate_lookup(window["times"])`` per
        gap if you construct the lookup inside the gap loop; see
        INTEGRATION NOTES for the (preferred) 2-arg alternative.
        """
        def _lookup(times):
            return self.sample_station(station_id, times)
        return _lookup


# --------------------------------------------------------------------- #
#  Training side-tensor builder                                         #
# --------------------------------------------------------------------- #
def build_side_tensor(
    sampler: StationCovariateSampler,
    station_ids: Sequence[str],
    start,
    end,
    cadence_minutes: int = 5,
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """Build the ``(n_stations, C, n_times)`` tensor CSDIWindowDataset expects.

    The time axis is a regular ``cadence_minutes`` grid over
    ``[start, end]`` -- the SAME 5-min grid as the station cache, so
    window slicing ``self.side[s, :, t0:t1]`` in CSDIWindowDataset lines
    up index-for-index with the observation windows.

    With hourly-or-slower sources this stores repeated values along T;
    at float32 (86 stations x 16 ch x a 3-yr 5-min axis) that is ~1.7 GB,
    acceptable for a one-time cached artifact. Pass ``out_path`` to save
    a compressed .npz with the times axis for verification.
    """
    times = pd.date_range(pd.Timestamp(start), pd.Timestamp(end),
                          freq=f"{cadence_minutes}min")
    log.info("Building side tensor: %d stations x %d ch x %d steps",
             len(station_ids), N_CHANNELS, len(times))

    side = np.full((len(station_ids), N_CHANNELS, len(times)),
                   np.nan, dtype=np.float32)
    for s, sid in enumerate(station_ids):
        side[s] = sampler.sample_station(sid, times)
        if (s + 1) % 10 == 0 or s + 1 == len(station_ids):
            log.info("  side tensor: %d/%d stations", s + 1, len(station_ids))

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        np.savez_compressed(
            tmp, side=side,
            station_ids=np.asarray(list(station_ids)),
            times=times.to_numpy(dtype="datetime64[ns]"),
        )
        import os
        os.replace(tmp, out_path)          # atomic write, house style
        log.info("Wrote side tensor to %s", out_path)
    return side


# --------------------------------------------------------------------- #
#  Drop-in replacement for CovariateStack.colocate_to_stations          #
# --------------------------------------------------------------------- #
# Paste this METHOD over the stub in satellite_loader.py (CovariateStack),
# and give the class a ``sampler: StationCovariateSampler`` attribute set
# at construction. Note the signature now REQUIRES station_id -- the old
# stub could not be correct without it.
#
#     def colocate_to_stations(self, station_id: str, times) -> np.ndarray:
#         """Return (C, T) covariates sampled at ``station_id``'s grid cell.
#
#         Shares StationCovariateSampler.sample_station with the training
#         tensor builder, so train-time and fill-time side information are
#         produced by the same code path.
#         """
#         return self.sampler.sample_station(station_id, times)
#
# --------------------------------------------------------------------- #
#  INTEGRATION NOTES                                                    #
# --------------------------------------------------------------------- #
# (a) runner.py -- thread station_id through (preferred, explicit):
#       _impute_long_gaps: change the call at ~line 323 from
#           side=covariate_lookup(window["times"])[None],
#       to
#           side=covariate_lookup(row["station_id"], window["times"])[None],
#       and in run_pipeline.py pass
#           covariate_lookup=sampler.sample_station
#       (bound method; 2-arg signature matches).
#
#     Alternative with zero runner changes: inside the gap loop build
#           covariate_lookup = sampler.lookup_for(row["station_id"])
#     but that still edits the loop, so the explicit 2-arg form is cleaner.
#
# (b) run_pipeline.py csdi branch -- replace the NotImplementedError:
#       md = <station metadata DataFrame>            # id, lat, lon
#       sampler = StationCovariateSampler(cfg.paths.cache_root, md)
#       side = build_side_tensor(sampler, md["station_id"].tolist(),
#                                start=cfg.train.start, end=cfg.train.end,
#                                out_path=Path(cfg.paths.cache_root) / "csdi_side.npz")
#       dataset = CSDIWindowDataset(values, mask, side, ...)
#       trainer = CSDITrainer(...); trainer.fit()
#     (values/mask come from the QC'd station cache pivoted to
#      (n_stations, V, n_times) on the same 5-min axis -- keep the
#      station ordering identical between values, mask, and side.)
#
# (c) Consistency check to run once after wiring (cheap, catches
#     ordering bugs): for one station and one day, assert
#         np.allclose(side[s, :, t0:t1],
#                     sampler.sample_station(station_ids[s], times[t0:t1]),
#                     equal_nan=True)
#     i.e. the cached training tensor equals a fresh runtime sample.
#
# (d) n_side: CSDIConfig.n_side is 16 and N_CHANNELS is 16 -- if the
#     channel list ever grows, change BOTH or the input projection
#     will silently mis-map channels.
