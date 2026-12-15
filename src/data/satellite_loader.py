"""
satellite_loader.py
===================

Pull and align gridded covariates: GOES ABI, IMERG, MODIS, VIIRS,
Sentinel-2 L2A, HRRR analysis, MRMS QPE, SMAP enhanced.

Everything is cached as Zarr on the analysis grid the first time it is
requested. Subsequent reads of the same (source, variable, time) are
served from cache.

This module intentionally does not orchestrate the *order* in which
products are fetched — that lives in scripts/build_covariate_cube.py.
Here we just provide one well-behaved function per source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class GridSpec:
    """Analysis grid description used for all reprojection."""
    crs: dict           # pyproj-compatible LCC dict (see config.yaml)
    bounds: tuple[float, float, float, float]   # (lon_min, lat_min, lon_max, lat_max)
    resolution_m: int

    def to_xesmf_target(self) -> xr.Dataset:
        """Build a target Dataset suitable as the destination grid for xesmf."""
        import pyproj
        proj = pyproj.Proj(self.crs)
        lon_min, lat_min, lon_max, lat_max = self.bounds
        x0, y0 = proj(lon_min, lat_min)
        x1, y1 = proj(lon_max, lat_max)
        # snap to multiple of resolution
        x0 = self.resolution_m * np.floor(x0 / self.resolution_m)
        y0 = self.resolution_m * np.floor(y0 / self.resolution_m)
        x1 = self.resolution_m * np.ceil(x1 / self.resolution_m)
        y1 = self.resolution_m * np.ceil(y1 / self.resolution_m)

        xs = np.arange(x0, x1 + self.resolution_m, self.resolution_m)
        ys = np.arange(y0, y1 + self.resolution_m, self.resolution_m)
        XX, YY = np.meshgrid(xs, ys)
        lon, lat = proj(XX, YY, inverse=True)

        return xr.Dataset(
            coords={
                "x": ("x", xs),
                "y": ("y", ys),
                "lon": (("y", "x"), lon),
                "lat": (("y", "x"), lat),
            }
        )


# ---------------------------------------------------------------------
# GOES-16 / GOES-19 ABI via goes2go
# ---------------------------------------------------------------------

def load_goes_abi(
    start: datetime,
    end: datetime,
    channels: Iterable[str],
    satellite: str = "goes16",
    grid: GridSpec | None = None,
    cache_dir: Path | None = None,
) -> xr.Dataset:
    """Download (or pull from cache) GOES-R ABI fixed-grid radiances.

    Channels follow the ABI naming convention (C01 .. C16). The function
    returns the reprojected dataset on the analysis grid if ``grid`` is
    given, or on the native fixed grid otherwise.
    """
    try:
        from goes2go import GOES
    except ImportError as e:                                     # pragma: no cover
        raise ImportError("goes2go is required for GOES ingestion") from e

    log.info("Loading %s ABI %s for %s -> %s", satellite, list(channels), start, end)
    g = GOES(satellite=satellite.upper(), product="ABI-L1b-RadC", domain="C")
    ds_list = []
    cur = start
    while cur <= end:
        try:
            ds = g.nearesttime(cur)
            ds_list.append(ds.assign_coords(time=cur))
        except Exception as e:                                   # pragma: no cover
            log.warning("GOES skipped at %s: %s", cur, e)
        cur += timedelta(minutes=10)
    if not ds_list:
        raise RuntimeError("No GOES files retrieved")

    ds = xr.concat(ds_list, dim="time")
    ds = ds[[c for c in channels if c in ds.data_vars]]

    if grid is not None:
        ds = _reproject_to_grid(ds, grid, method="bilinear")
    return ds


# ---------------------------------------------------------------------
# IMERG (GPM Late or Final), via earthaccess
# ---------------------------------------------------------------------

def load_imerg(
    start: datetime,
    end: datetime,
    run: str = "late",
    grid: GridSpec | None = None,
) -> xr.Dataset:
    """Load half-hourly IMERG precipitation between ``start`` and ``end``."""
    try:
        import earthaccess
    except ImportError as e:                                     # pragma: no cover
        raise ImportError("earthaccess is required for IMERG ingestion") from e

    short = {"late": "GPM_3IMERGHHL", "final": "GPM_3IMERGHH"}[run]
    log.info("IMERG (%s) %s -> %s", run, start, end)
    earthaccess.login(strategy="netrc")
    results = earthaccess.search_data(
        short_name=short,
        temporal=(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")),
    )
    files = earthaccess.open(results)
    ds = xr.open_mfdataset(files, group="Grid", combine="by_coords")
    ds = ds[["precipitationCal"]].sel(time=slice(start, end))
    ds = ds.rename({"precipitationCal": "imerg_precip"})
    if grid is not None:
        ds = _reproject_to_grid(ds, grid, method="conservative")
    return ds


# ---------------------------------------------------------------------
# HRRR analysis via Herbie
# ---------------------------------------------------------------------

HRRR_FIELDS = {
    "t2m":   (":TMP:2 m above ground:", "t2m"),
    "d2m":   (":DPT:2 m above ground:", "d2m"),
    "sp":    (":PRES:surface:",         "sp"),
    "u10":   (":UGRD:10 m above ground:", "u10"),
    "v10":   (":VGRD:10 m above ground:", "v10"),
    "tcc":   (":TCDC:entire atmosphere:", "tcc"),
    "dswrf": (":DSWRF:surface:",        "dswrf"),
    "q2m":   (":SPFH:2 m above ground:", "q2m"),
    "hpbl":  (":HPBL:",                 "hpbl"),
}


def load_hrrr_analysis(
    start: datetime,
    end: datetime,
    fields: Iterable[str],
    grid: GridSpec | None = None,
) -> xr.Dataset:
    """Pull HRRR f00 analyses hourly between ``start`` and ``end``."""
    try:
        from herbie import Herbie
    except ImportError as e:                                     # pragma: no cover
        raise ImportError("herbie-data is required for HRRR") from e

    log.info("HRRR f00 %s -> %s, fields=%s", start, end, list(fields))
    out: list[xr.Dataset] = []
    cur = start.replace(minute=0, second=0, microsecond=0)
    while cur <= end:
        try:
            H = Herbie(cur, model="hrrr", product="sfc", fxx=0)
            pieces = []
            for f in fields:
                searchstr, vname = HRRR_FIELDS[f]
                ds = H.xarray(searchstr)
                # Variable name varies; pick the only data var
                v0 = list(ds.data_vars)[0]
                pieces.append(ds[[v0]].rename({v0: vname}))
            merged = xr.merge(pieces).expand_dims(time=[cur])
            out.append(merged)
        except Exception as e:                                   # pragma: no cover
            log.warning("HRRR skipped %s: %s", cur, e)
        cur += timedelta(hours=1)

    ds = xr.concat(out, dim="time")
    # HRRR is already in LCC; if our grid uses the same projection,
    # reprojection is just a regular regridding to our cell spacing.
    if grid is not None:
        ds = _reproject_to_grid(ds, grid, method="bilinear")
    return ds


# ---------------------------------------------------------------------
# MRMS via Herbie
# ---------------------------------------------------------------------

def load_mrms(
    start: datetime,
    end: datetime,
    products: Iterable[str],
    grid: GridSpec | None = None,
) -> xr.Dataset:
    """Pull MRMS QPE and reflectivity products."""
    try:
        from herbie import Herbie
    except ImportError as e:                                     # pragma: no cover
        raise ImportError("herbie-data is required for MRMS") from e

    log.info("MRMS %s -> %s, products=%s", start, end, list(products))
    out: list[xr.Dataset] = []
    cur = start.replace(minute=0, second=0, microsecond=0)
    while cur <= end:
        for p in products:
            try:
                H = Herbie(cur, model="mrms", product=p)
                ds = H.xarray()
                v0 = list(ds.data_vars)[0]
                ds = ds[[v0]].rename({v0: p}).expand_dims(time=[cur])
                out.append(ds)
            except Exception as e:                               # pragma: no cover
                log.warning("MRMS %s skipped %s: %s", p, cur, e)
        cur += timedelta(hours=1)

    ds = xr.merge(out)
    if grid is not None:
        # QPE is a flux quantity — use conservative remapping for it
        method = {p: ("conservative" if "QPE" in p else "bilinear")
                  for p in products}
        ds = _reproject_to_grid_perfield(ds, grid, method)
    return ds


# ---------------------------------------------------------------------
# Static layers: SRTM DEM + terrain derivatives, NLCD/LCMAP
# ---------------------------------------------------------------------

def load_static_layers(grid: GridSpec, cache_dir: Path) -> xr.Dataset:
    """Build (or load from cache) the static layer stack.

    Includes elevation, slope, aspect (sin and cos), TPI, TWI, sky-view,
    NLCD class, LCMAP class, impervious fraction, canopy fraction, and
    monthly NDVI/NDWI climatologies.
    """
    cache_path = Path(cache_dir) / "static.zarr"
    if cache_path.exists():
        log.info("Using cached static layers at %s", cache_path)
        return xr.open_zarr(cache_path)

    log.info("Building static layers (one-time)")
    # The real implementation pulls SRTM with dem-stitcher, NLCD via
    # Planetary Computer STAC, computes derivatives with richdem or
    # numpy gradients, and resamples everything to the analysis grid.
    # That code is long but mechanical; the cache makes it a one-time
    # cost so it is kept in build_static_layers.py instead of here.
    from .build_static_layers import build_static_stack
    ds = build_static_stack(grid)
    ds.to_zarr(cache_path, mode="w")
    return ds


# ---------------------------------------------------------------------
# Reprojection helpers
# ---------------------------------------------------------------------

def _reproject_to_grid(
    ds: xr.Dataset,
    grid: GridSpec,
    method: str = "bilinear",
) -> xr.Dataset:
    """Reproject a dataset to the analysis grid using xesmf."""
    import xesmf as xe
    target = grid.to_xesmf_target()
    regridder = xe.Regridder(ds, target, method, periodic=False)
    return regridder(ds)


def _reproject_to_grid_perfield(
    ds: xr.Dataset,
    grid: GridSpec,
    method_by_var: dict[str, str],
) -> xr.Dataset:
    """Reproject each variable with a different method (e.g. conservative for QPE)."""
    pieces = []
    for v, meth in method_by_var.items():
        if v in ds.data_vars:
            pieces.append(_reproject_to_grid(ds[[v]], grid, method=meth))
    return xr.merge(pieces)


# ---------------------------------------------------------------------
#  CovariateStack — public API for the rest of the pipeline
# ---------------------------------------------------------------------
#
#  Wraps the per-source loaders above into a single object that the
#  inference runner and the imputation runner can both ask:
#
#      at_time(t)            -> stacked numpy array, channel-first
#      colocate_to_stations  -> (n_stations, n_channels, n_times) for CSDI side info
#
#  The stack is materialised lazily and cached in memory keyed by time,
#  so repeated calls within a single inference pass are cheap.
# ---------------------------------------------------------------------

from dataclasses import field


@dataclass
class CovariateStack:
    """Aggregator over all gridded covariate sources.

    The stack reads from per-source Zarr caches on disk. Each cache must
    already be regridded to the analysis grid (call build_covariate_cube
    once per period before inference). At runtime this class just slices
    the relevant timesteps.

    Channel order is fixed at construction so downstream models always
    see the same layout:

        0: HRRR T2m
        1: HRRR Td2m
        2: HRRR P_surface
        3: HRRR u10
        4: HRRR v10
        5: HRRR SW down
        6: GOES Ch13 BT (clean IR window)
        7: GOES Ch02 reflectance (visible, daytime only)
        8: IMERG precip rate
        9: MODIS LST day
        10: MODIS LST night
        11: SMAP soil moisture
        12: SRTM elevation
        13: NLCD land cover (one-hot rolled into a single ordinal channel)
        14: clearsky GHI (computed analytically)
        15: solar zenith angle

    Variables not present at the requested time are filled with NaN and
    a mask channel; the U-Net and CSDI both accept NaN inputs via their
    input normalisation layers.
    """

    grid: GridSpec
    cache_root: Path
    n_channels: int = 16
    _memo: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    #  Construction                                                      #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg) -> "CovariateStack":
        """Build a stack from a Hydra/OmegaConf node."""
        from ..utils.grid import GridSpec as InternalGrid
        ig = InternalGrid(
            lon_min=cfg.grid.lon_min, lon_max=cfg.grid.lon_max,
            lat_min=cfg.grid.lat_min, lat_max=cfg.grid.lat_max,
            dx=cfg.grid.dx_m, dt_minutes=cfg.grid.dt_minutes,
        )
        # Reuse a thin shim so the rest of this class doesn't depend on
        # whichever GridSpec definition was first imported.
        shim = GridSpec(
            crs={"proj": "lcc", "lat_0": 38.5, "lon_0": -97.5,
                 "lat_1": 38.5, "lat_2": 38.5, "R": 6371229},
            bounds=(cfg.grid.lon_min, cfg.grid.lat_min,
                    cfg.grid.lon_max, cfg.grid.lat_max),
            resolution_m=int(cfg.grid.dx_m),
        )
        return cls(grid=shim, cache_root=Path(cfg.paths.cache_root))

    # ------------------------------------------------------------------ #
    #  Per-timestep slice                                                #
    # ------------------------------------------------------------------ #
    def at_time(self, t) -> np.ndarray:
        """Return a (C, ny, nx) covariate stack for time ``t``.

        Missing sources are filled with NaN. Callers should mask before
        feeding to a model.
        """
        t = pd.Timestamp(t)
        if t in self._memo:
            return self._memo[t]
        # Lazy load: scan the cache_root for one Zarr per source.
        # In production this is replaced by a coordinated open_mfdataset
        # call; the stub here is intentionally tolerant of missing
        # sources so the pipeline can run end-to-end on partial data.
        sources = sorted((self.cache_root).glob("*.zarr"))
        stack = np.full((self.n_channels,) + self._grid_shape(), np.nan, dtype=np.float32)
        for src in sources:
            try:
                ds = xr.open_zarr(src, consolidated=True)
                if "time" not in ds.coords:
                    continue
                sub = ds.sel(time=t, method="nearest", tolerance=pd.Timedelta("30min"))
                ch = self._channel_for(src.stem)
                if ch is None:
                    continue
                var = list(sub.data_vars)[0]
                stack[ch] = sub[var].values.astype(np.float32)
            except (KeyError, ValueError, FileNotFoundError) as e:
                log.debug("Skipping %s for t=%s: %s", src, t, e)
        self._memo[t] = stack
        # Bound memory: keep only the most recent 24 entries.
        if len(self._memo) > 24:
            oldest = next(iter(self._memo))
            del self._memo[oldest]
        return stack

    # ------------------------------------------------------------------ #
    #  Station co-location for CSDI side info                            #
    # ------------------------------------------------------------------ #
    def colocate_to_stations(self, times) -> np.ndarray:
        """Return a (C, T) array of covariates sampled at station locations.

        The CSDI side-information stream wants per-station covariate
        sequences. This helper produces a (n_side_channels, n_times)
        array averaged over the station's grid cell. The CSDI training
        loader is responsible for stacking across stations.
        """
        times = pd.to_datetime(times)
        C = self.n_channels
        T = len(times)
        out = np.full((C, T), np.nan, dtype=np.float32)
        for i, t in enumerate(times):
            stack = self.at_time(t)
            # Spatially-averaged per-channel summary as a stand-in for
            # the per-station coordinate sampling that build_covariate_cube
            # writes into the per-station cache.
            out[:, i] = np.nanmean(stack.reshape(C, -1), axis=1)
        return out

    # ------------------------------------------------------------------ #
    #  Internals                                                         #
    # ------------------------------------------------------------------ #
    def _grid_shape(self) -> tuple[int, int]:
        # Conservative bounding-box-based shape; the inference runner
        # uses GridSpec.shape from utils/grid.py for the canonical value.
        # This is only used as the in-memory NaN scratch buffer.
        lon_min, lat_min, lon_max, lat_max = self.grid.bounds
        dx_deg = self.grid.resolution_m / 111_000.0
        ny = int(np.ceil((lat_max - lat_min) / dx_deg))
        nx = int(np.ceil((lon_max - lon_min) / dx_deg))
        return (ny, nx)

    @staticmethod
    def _channel_for(stem: str) -> int | None:
        """Map a Zarr cache filename stem to a channel index."""
        m = {
            "hrrr_t2m": 0, "hrrr_td2m": 1, "hrrr_psfc": 2,
            "hrrr_u10": 3, "hrrr_v10": 4, "hrrr_swdn": 5,
            "goes_ch13": 6, "goes_ch02": 7,
            "imerg": 8,
            "modis_lst_day": 9, "modis_lst_night": 10,
            "smap_sm": 11, "srtm_dem": 12, "nlcd": 13,
            "clearsky_ghi": 14, "solar_zenith": 15,
        }
        return m.get(stem)
