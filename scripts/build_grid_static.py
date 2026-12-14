#!/usr/bin/env python
"""
build_grid_static.py
====================

One-time builder for the static (time-invariant) layers on the analysis
grid. Mosaics the SRTM 1-arcsec GeoTIFF tiles in SRTM/, warps the mosaic
onto the GridSpec LCC 500 m grid, derives slope/aspect, and writes
``data/static/static.zarr``.

Output Zarr layers (all on the (y, x) analysis grid):
    elevation   : metres (float32)
    slope        : radians (float32)
    aspect_sin   : sin(aspect), dimensionless
    aspect_cos   : cos(aspect), dimensionless

These line up with what build_feature_block() expects in `static_ds`
(it reads static_ds["elevation"]). slope/aspect are extras the U-Net can
use as terrain channels.

Usage:
    python scripts/build_grid_static.py                  # Kentucky (default)
    python scripts/build_grid_static.py --network ny     # New York
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("build_grid_static")

SRTM_DIR = ROOT / "SRTM"
OUT_ZARR = ROOT / "data" / "static" / "static.zarr"

# Both are rebound in main() when --network names a non-Kentucky network.
# build_dem_on_grid() globs SRTM_DIR, so the tile directory is part of the
# network configuration, not a fixed constant.
KY_STATIC_ZARR = OUT_ZARR


def build_dem_on_grid(grid: GridSpec) -> np.ndarray:
    """Mosaic SRTM tiles and warp to the analysis grid. Returns (ny, nx) f32 metres."""
    import rasterio
    from rasterio.merge import merge
    from rasterio.warp import reproject, Resampling
    from rasterio.io import MemoryFile

    tiles = sorted(SRTM_DIR.glob("*.tif"))
    if not tiles:
        raise FileNotFoundError(f"No .tif tiles under {SRTM_DIR}")
    log.info("Mosaicking %d SRTM tiles ...", len(tiles))

    srcs = [rasterio.open(p) for p in tiles]
    try:
        mosaic, mosaic_transform = merge(srcs)  # (1, H, W) in src CRS (EPSG:4326)
        src_crs = srcs[0].crs
        src_nodata = srcs[0].nodata
    finally:
        for s in srcs:
            s.close()

    mosaic = mosaic[0].astype(np.float32)
    if src_nodata is not None:
        mosaic = np.where(mosaic == src_nodata, np.nan, mosaic)
    log.info("Mosaic shape %s in %s", mosaic.shape, src_crs)

    # Destination grid geometry (LCC). GridSpec y_coords ascend (north-up in
    # value); rasterio transforms expect origin at top-left with negative dy.
    ny, nx = grid.shape
    xmin, ymin, xmax, ymax = grid.projected_bounds
    from rasterio.transform import from_origin
    dst_transform = from_origin(xmin, ymax, grid.dx, grid.dx)  # top-left origin
    dst = np.full((ny, nx), np.nan, dtype=np.float32)

    log.info("Warping mosaic -> LCC grid (%d x %d) ...", ny, nx)
    reproject(
        source=mosaic,
        destination=dst,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=grid.crs.to_proj4(),
        resampling=Resampling.bilinear,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )

    # dst is top-left origin (row 0 = north). GridSpec convention: y ascends
    # northward with y_coords ascending, and build_feature_block reshapes
    # static_ds["elevation"] with (y, x). empty_dataset() stores y ascending,
    # so flip rows so row 0 == ymin (south) to match y_coords ordering.
    dst = dst[::-1, :].copy()

    n_void = int(np.isnan(dst).sum())
    if n_void:
        log.warning("DEM has %d void cells after warp; filling with nearest.", n_void)
        dst = _fill_nan_nearest(dst)
    return dst


def _fill_nan_nearest(a: np.ndarray) -> np.ndarray:
    """Fill NaNs by nearest-valid using a distance transform."""
    from scipy import ndimage
    mask = np.isnan(a)
    if not mask.any():
        return a
    idx = ndimage.distance_transform_edt(
        mask, return_distances=False, return_indices=True
    )
    return a[tuple(idx)]


def derive_slope_aspect(elev: np.ndarray, dx: float):
    """Central-difference slope (radians) and aspect (sin, cos)."""
    dzdy, dzdx = np.gradient(elev, dx, dx)
    slope = np.arctan(np.hypot(dzdx, dzdy)).astype(np.float32)
    aspect = np.arctan2(-dzdy, dzdx).astype(np.float32)
    return slope, np.sin(aspect).astype(np.float32), np.cos(aspect).astype(np.float32)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--network", default=None,
                    help="analysis network from src/config/network.py (e.g. 'ny'). "
                         "Omit for the historical Kentucky behaviour.")
    ap.add_argument("--dem-dir", default=None,
                    help="override the tile directory")
    ap.add_argument("--out", default=None,
                    help="override the output Zarr path")
    ap.add_argument("--force", action="store_true",
                    help="permit overwriting an existing store (the write is "
                         "mode='w', so this destroys the previous build)")
    args = ap.parse_args()

    global SRTM_DIR, OUT_ZARR

    # Omitting --network takes the original path exactly: GridSpec() with its
    # own defaults, the module-level constants untouched, no config import.
    netspec = None
    if args.network:
        from src.config.network import for_network, assert_bounds_verified
        netspec = for_network(args.network)
        assert_bounds_verified(netspec)
        log.info("Network: %s (%s)", netspec.name, netspec.long_name)

    if netspec is not None and netspec.name != "ky":
        if args.dem_dir is None:
            if netspec.dem_dir is None:
                log.error("NetworkSpec %r has dem_dir=None. Set it in "
                          "src/config/network.py or pass --dem-dir.", netspec.name)
                return 2
            SRTM_DIR = Path(netspec.dem_dir)
        if args.out is None:
            if netspec.static_zarr is None:
                log.error("NetworkSpec %r has static_zarr=None. Set it in "
                          "src/config/network.py or pass --out.", netspec.name)
                return 2
            OUT_ZARR = Path(netspec.static_zarr)

    if args.dem_dir:
        SRTM_DIR = Path(args.dem_dir)
    if args.out:
        OUT_ZARR = Path(args.out)

    # Never write a non-Kentucky build into the Kentucky store.
    if netspec is not None and netspec.name != "ky":
        try:
            same = OUT_ZARR.resolve() == KY_STATIC_ZARR.resolve()
        except OSError:
            same = str(OUT_ZARR) == str(KY_STATIC_ZARR)
        if same:
            log.error("Refusing to write network %r into the Kentucky static "
                      "store at %s.", netspec.name, KY_STATIC_ZARR)
            return 2

    # The write below is mode="w". Without this guard a stray invocation
    # destroys an existing store before anyone notices.
    if OUT_ZARR.exists() and not args.force:
        log.error("%s already exists and the write mode is 'w', which would "
                  "destroy it. Pass --force to rebuild deliberately.", OUT_ZARR)
        return 2

    net_name = netspec.name if netspec is not None else "ky"
    log.info("Tiles : %s", SRTM_DIR)
    log.info("Output: %s", OUT_ZARR)

    if netspec is None:
        grid = GridSpec()  # uses config defaults baked into the dataclass
    else:
        # Explicit keywords, so this works against the current unpatched
        # GridSpec whose defaults are still the Kentucky bbox.
        grid = GridSpec(lon_min=netspec.lon_min, lon_max=netspec.lon_max,
                        lat_min=netspec.lat_min, lat_max=netspec.lat_max,
                        dx=netspec.dx, dt_minutes=netspec.dt_minutes)
    ny, nx = grid.shape
    log.info("Analysis grid: %s (ny=%d, nx=%d), dx=%.0f m", net_name, ny, nx, grid.dx)

    elev = build_dem_on_grid(grid)
    log.info("Elevation: min=%.1f max=%.1f mean=%.1f m",
             float(np.nanmin(elev)), float(np.nanmax(elev)), float(np.nanmean(elev)))

    slope, asp_sin, asp_cos = derive_slope_aspect(elev, grid.dx)

    import xarray as xr
    lon2d, lat2d = grid.lonlat_fields()
    ds = xr.Dataset(
        data_vars={
            "elevation":  (("y", "x"), elev),
            "slope":      (("y", "x"), slope),
            "aspect_sin": (("y", "x"), asp_sin),
            "aspect_cos": (("y", "x"), asp_cos),
        },
        coords={
            "x": ("x", grid.x_coords.astype(np.float64)),
            "y": ("y", grid.y_coords.astype(np.float64)),
            "lon": (("y", "x"), lon2d.astype(np.float32)),
            "lat": (("y", "x"), lat2d.astype(np.float32)),
        },
    )
    ds.attrs["crs_proj4"] = grid.crs.to_proj4()
    ds.attrs["dx_m"] = float(grid.dx)
    ds.attrs["source"] = "SRTM 1-arcsec v3, mosaicked + warped to HRRR LCC"
    ds.attrs["network"] = net_name
    ds.attrs["grid_shape"] = [int(ny), int(nx)]
    ds.attrs["dem_dir"] = str(SRTM_DIR)
    ds.attrs["built_utc"] = __import__("datetime").datetime.utcnow().isoformat()

    OUT_ZARR.parent.mkdir(parents=True, exist_ok=True)
    chunks = {"y": min(512, ny), "x": min(512, nx)}
    ds.chunk(chunks).to_zarr(OUT_ZARR, mode="w")
    log.info("Wrote %s", OUT_ZARR)
    log.info("Layers: %s", list(ds.data_vars))

    # Domain statistics are dominated by the multi-state buffer: the Kentucky
    # domain reaches 1931 m in the southern Appalachians against Black
    # Mountain's 1263 m. Anything quoted in a manuscript must be state-masked.
    if netspec is not None and netspec.mask_path:
        try:
            mp = Path(netspec.mask_path)
            if mp.exists():
                with np.load(mp, allow_pickle=False) as mz:
                    m = mz["mask"]
                if m.shape == elev.shape:
                    inside = elev[m & np.isfinite(elev)]
                    log.info("Elevation INSIDE %s: min=%.1f median=%.1f max=%.1f m "
                             "(%d cells)", net_name.upper(), float(inside.min()),
                             float(np.median(inside)), float(inside.max()),
                             int(inside.size))
                    log.info("  the masked maximum is the manuscript number; the "
                             "domain maximum above includes the buffer")
                else:
                    log.warning("Mask shape %s does not match grid %s; skipping "
                                "masked statistics.", m.shape, elev.shape)
        except Exception as e:
            log.warning("Could not compute masked statistics (%s)", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
