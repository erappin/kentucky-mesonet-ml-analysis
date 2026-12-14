#!/usr/bin/env python
"""
fetch_hrrr.py
=============

Fetch HRRR F00 (analysis) surface fields via Herbie, subset to the
Kentucky analysis domain + buffer, regrid from HRRR's native 3 km LCC
onto the project's 500 m LCC GridSpec, and write a covariate Zarr that
build_feature_block() / TileDataset can read.

Fields (from config/config.yaml covariates.dynamic.hrrr, cycle f00):
    t2m   2-m temperature              (TMP:2 m)
    d2m   2-m dew point                (DPT:2 m)
    sp    surface pressure             (PRES:surface)
    u10   10-m u wind                  (UGRD:10 m)
    v10   10-m v wind                  (VGRD:10 m)
    tcc   total cloud cover            (TCDC:entire atmosphere)
    dswrf downward shortwave           (DSWRF:surface)
    q2m   2-m specific humidity        (SPFH:2 m)
    hpbl  boundary-layer height        (HPBL:surface)

HRRR is natively Lambert Conformal Conic matching the project grid
(lat_0=38.5, lon_0=-97.5), so NO reprojection is needed — only a regrid
(resample) from 3 km onto the 500 m cell centers via nearest-neighbor
(fields are smooth; bilinear optional).

Output: data/cache/hrrr/covariate_hrrr.zarr with dims (time, y, x) and
one data variable per field, on the GridSpec grid.

IMPORTANT — network: Herbie pulls HRRR from NOAA's AWS S3 bucket
(noaa-hrrr-bdp-pds). If this server cannot reach AWS S3, the script
fails fast with guidance. In that case, run this on a machine WITH
access and rsync the resulting Zarr to the server (same pattern as the
station CSVs and SRTM tiles).

Usage:
    # smoke test: one day
    python scripts/fetch_hrrr.py --start 2024-07-01 --end 2024-07-02

    # a full training year
    python scripts/fetch_hrrr.py --start 2021-01-01 --end 2022-01-01
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib")
# pyproj warns when serializing a CRS to a PROJ string (we store crs as an attr);
# the round-trip loss does not affect us since we keep the authoritative GridSpec.
warnings.filterwarnings("ignore", message=".*lose important projection information.*")
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("fetch_hrrr")

OUT_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"

# canonical short name -> (Herbie search regex for the GRIB message)
HRRR_FIELDS = {
    "t2m":   ":TMP:2 m above ground:",
    "d2m":   ":DPT:2 m above ground:",
    "sp":    ":PRES:surface:",
    "u10":   ":UGRD:10 m above ground:",
    "v10":   ":VGRD:10 m above ground:",
    "tcc":   ":TCDC:entire atmosphere:",
    "dswrf": ":DSWRF:surface:",
    "q2m":   ":SPFH:2 m above ground:",
    "hpbl":  ":HPBL:surface:",
}

# Combined search string (one regex matching all wanted messages) keeps the
# GRIB subset download small.
SEARCH = "|".join(v for v in HRRR_FIELDS.values())


def check_network():
    """Fail fast with guidance if the HRRR S3 bucket is unreachable."""
    import socket
    try:
        socket.create_connection(("noaa-hrrr-bdp-pds.s3.amazonaws.com", 443), timeout=10)
        return True
    except OSError as e:
        log.error("Cannot reach NOAA HRRR S3 bucket: %s", e)
        log.error("This server appears to have no outbound access to AWS S3.")
        log.error("Options: (1) ask your admin to allow "
                  "noaa-hrrr-bdp-pds.s3.amazonaws.com, or (2) run this script "
                  "on a machine WITH access and rsync the resulting Zarr at "
                  "%s to the server.", OUT_ZARR)
        return False


def regrid_to_gridspec(field_2d, hrrr_lon, hrrr_lat, grid: GridSpec, nn_idx=None):
    """Nearest-neighbor regrid an HRRR field onto the GridSpec cell centers.

    field_2d : (ny_h, nx_h) HRRR field
    hrrr_lon/lat : (ny_h, nx_h) HRRR cell-center lon/lat (degrees)
    Returns (ny, nx) on the analysis grid, plus the cached nn_idx for reuse.
    """
    from scipy.spatial import cKDTree
    ny, nx = grid.shape
    if nn_idx is None:
        # Project both grids to the SAME LCC metres and match by nearest.
        hx, hy = grid.lonlat_to_xy(hrrr_lon.ravel(), hrrr_lat.ravel())
        tree = cKDTree(np.column_stack([hx, hy]))
        gx, gy = np.meshgrid(grid.x_coords, grid.y_coords)
        _, idx = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), k=1)
        nn_idx = idx
    out = field_2d.ravel()[nn_idx].reshape(ny, nx).astype(np.float32)
    return out, nn_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-07-01")
    ap.add_argument("--end", default="2024-07-02")
    ap.add_argument("--regrid", choices=["nearest"], default="nearest")
    ap.add_argument("--flush-every", type=int, default=168,
                    help="write to Zarr every N kept hours (bounds memory; "
                         "an interruption loses at most this many hours)")
    ap.add_argument("--out", default=None,
                    help="override output Zarr path (use a scratch path to test "
                         "without touching the live store)")
    ap.add_argument("--network", default=None,
                    help="analysis network from src/config/network.py (e.g. 'ny'). "
                         "Omit for the historical Kentucky behaviour, which is "
                         "left byte-identical.")
    args = ap.parse_args()

    global OUT_ZARR

    # --- resolve the network, if one was named -----------------------------
    # Omitting --network takes the original path exactly: GridSpec() with its
    # own defaults, OUT_ZARR untouched, and no config import at all.
    netspec = None
    if args.network:
        from src.config.network import for_network, assert_bounds_verified
        netspec = for_network(args.network)
        assert_bounds_verified(netspec)
        log.info("Network: %s (%s)", netspec.name, netspec.long_name)

    if args.out:
        OUT_ZARR = Path(args.out)
        log.info("Output store overridden -> %s", OUT_ZARR)
    elif netspec is not None and netspec.name != "ky":
        if netspec.hrrr_zarr is None:
            log.error("NetworkSpec %r has hrrr_zarr=None. Set it in "
                      "src/config/network.py, or pass --out explicitly. "
                      "Refusing to fall back to the default store.",
                      netspec.name)
            return 2
        OUT_ZARR = Path(netspec.hrrr_zarr)
        log.info("Output store from NetworkSpec -> %s", OUT_ZARR)

    # --- refuse to write a non-Kentucky network into the Kentucky store ----
    if netspec is not None and netspec.name != "ky":
        ky_store = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr")
        try:
            same = OUT_ZARR.resolve() == ky_store.resolve()
        except OSError:
            same = str(OUT_ZARR) == str(ky_store)
        if same:
            log.error("Refusing to write network %r into the Kentucky store at "
                      "%s. Appending here would corrupt the Part A and Part B "
                      "covariate cube.", netspec.name, ky_store)
            return 2

    if not check_network():
        return 2

    from herbie import Herbie
    import xarray as xr

    if netspec is None:
        grid = GridSpec()
    else:
        # Explicit keywords, so this works against the current unpatched
        # GridSpec whose defaults are still the Kentucky bbox.
        grid = GridSpec(lon_min=netspec.lon_min, lon_max=netspec.lon_max,
                        lat_min=netspec.lat_min, lat_max=netspec.lat_max,
                        dx=netspec.dx, dt_minutes=netspec.dt_minutes)
    ny, nx = grid.shape
    net_name = netspec.name if netspec is not None else "ky"
    log.info("Grid: %s  shape=(%d, %d)  dx=%.0f m  bbox=(%s, %s, %s, %s)",
             net_name, ny, nx, grid.dx,
             grid.lon_min, grid.lat_min, grid.lon_max, grid.lat_max)
    times = np.arange(args.start, args.end, np.timedelta64(1, "h"),
                      dtype="datetime64[h]")

    # --- resume support: skip hours already present in the store ---
    already = set()
    if OUT_ZARR.exists():
        # A store built for one network must never be appended to under
        # another. Older stores predate the stamp and are allowed through with
        # a warning rather than a hard failure.
        try:
            import zarr
            _root = zarr.open(str(OUT_ZARR), mode="r")
            _attrs = dict(_root.attrs)
            _stamped = _attrs.get("network")
            _shape = _attrs.get("grid_shape")
            if _stamped is None:
                log.warning("Existing store carries no network stamp (predates "
                            "this check). Verify it is the %r store before "
                            "appending.", net_name)
            elif str(_stamped) != net_name:
                log.error("Store at %s was built for network %r but this run is "
                          "%r. Refusing to append.", OUT_ZARR, _stamped, net_name)
                return 2
            if _shape is not None and list(_shape) != [ny, nx]:
                log.error("Store grid shape %s does not match this run's (%d, %d). "
                          "Refusing to append.", list(_shape), ny, nx)
                return 2
        except Exception as e:
            log.warning("Could not read store attrs (%s); proceeding.", e)
        try:
            import zarr
            zt = zarr.open(str(OUT_ZARR), mode="r")["time"]
            raw = np.asarray(zt[:])
            if np.issubdtype(raw.dtype, np.datetime64):
                existing = raw.astype("datetime64[ns]")
            else:
                units = dict(zt.attrs).get("units", "")
                if "since" in units:
                    word, _, since = units.partition(" since ")
                    epoch = np.datetime64(since.strip().split(".")[0].split("+")[0].replace("T", " "))
                    u = {"days": "D", "hours": "h", "minutes": "m", "seconds": "s"}.get(word.strip(), "h")
                    existing = (epoch + raw.astype(f"timedelta64[{u}]")).astype("datetime64[ns]")
                else:
                    existing = raw.astype("datetime64[ns]")
            already = {np.datetime64(t, "ns") for t in existing}
            log.info("Store exists with %d hours; will skip those already present.",
                     len(already))
        except Exception as e:
            log.warning("Could not read existing store times (%s); proceeding.", e)

    todo = [t for t in times if np.datetime64(t, "ns") not in already]
    log.info("Fetching HRRR F00: %d hours requested, %d remaining (%s .. %s)",
             len(times), len(todo), args.start, args.end)
    log.info("Fields: %s", list(HRRR_FIELDS))

    nn_idx = None
    hrrr_lon = hrrr_lat = None
    lon2d, lat2d = grid.lonlat_fields()
    # time=1 chunks: each hour independently compressed -> cheap single-hour
    # reads at train time, and no separate rechunk step needed afterwards.
    chunks = {"time": 1, "y": ny, "x": nx}

    def flush(accum, kept):
        """Write a batch of kept hours to the Zarr (append if it exists)."""
        if not kept:
            return
        data_vars = {f: (("time", "y", "x"), np.stack(accum[f]).astype(np.float32))
                     for f in HRRR_FIELDS}
        out = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ("time", np.array(kept)),
                "x": ("x", grid.x_coords.astype(np.float64)),
                "y": ("y", grid.y_coords.astype(np.float64)),
                "lon": (("y", "x"), lon2d.astype(np.float32)),
                "lat": (("y", "x"), lat2d.astype(np.float32)),
            },
        )
        out.attrs["source"] = "HRRR F00 analysis via Herbie, regridded to GridSpec LCC"
        out.attrs["crs_proj4"] = grid.crs.to_proj4()
        OUT_ZARR.parent.mkdir(parents=True, exist_ok=True)
        if OUT_ZARR.exists():
            out.chunk(chunks).to_zarr(OUT_ZARR, mode="a", append_dim="time")
        else:
            out.chunk(chunks).to_zarr(OUT_ZARR, mode="w")
        log.info("  flushed %d hours -> %s", len(kept), OUT_ZARR)

    accum = {f: [] for f in HRRR_FIELDS}
    kept_times = []
    n_fail = 0
    n_kept_total = 0

    for ti, t in enumerate(todo):
        ts = str(np.datetime64(t, "h")).replace("T", " ")
        try:
            H = Herbie(ts, model="hrrr", product="sfc", fxx=0)
            ds = H.xarray(SEARCH, remove_grib=True)
            # Herbie may return a list if messages span multiple level types.
            if isinstance(ds, list):
                ds = xr.merge(ds, compat="override", combine_attrs="override")
        except Exception as e:
            n_fail += 1
            log.warning("  %s: fetch failed (%s)", ts, str(e)[:120])
            continue

        if hrrr_lon is None:
            hrrr_lon = ds["longitude"].values
            hrrr_lat = ds["latitude"].values
            # HRRR longitudes are 0..360; convert to -180..180 for the LCC transform
            hrrr_lon = np.where(hrrr_lon > 180, hrrr_lon - 360, hrrr_lon)

        # Map each requested field to the variable name Herbie/cfgrib assigned.
        # cfgrib names vary; match by GRIB attrs where possible, else by order.
        varmap = _resolve_varnames(ds)
        ok = True
        per_field = {}
        for f in HRRR_FIELDS:
            vname = varmap.get(f)
            if vname is None or vname not in ds:
                ok = False
                break
            arr = np.asarray(ds[vname].values, dtype=np.float32)
            g, nn_idx = regrid_to_gridspec(arr, hrrr_lon, hrrr_lat, grid, nn_idx)
            per_field[f] = g
        if not ok:
            n_fail += 1
            log.warning("  %s: missing expected field(s); have %s", ts, list(ds.data_vars))
            continue

        for f in HRRR_FIELDS:
            accum[f].append(per_field[f])
        kept_times.append(np.datetime64(t, "ns"))
        if (ti + 1) % 24 == 0:
            log.info("  %d/%d remaining hours processed (%d kept this batch, %d failed)",
                     ti + 1, len(todo), len(kept_times), n_fail)
        # flush a batch to keep memory bounded and make the job resumable
        if len(kept_times) >= args.flush_every:
            flush(accum, kept_times)
            n_kept_total += len(kept_times)
            accum = {f: [] for f in HRRR_FIELDS}
            kept_times = []

    # final partial batch
    flush(accum, kept_times)
    n_kept_total += len(kept_times)

    if n_kept_total == 0:
        log.error("No HRRR hours fetched successfully.")
        return 1
    log.info("DONE. Wrote %d hours total to %s (%d failed/skipped)",
             n_kept_total, OUT_ZARR, n_fail)
    return 0


def _resolve_varnames(ds) -> dict:
    """Map our short field names to the variable names cfgrib produced.

    cfgrib/Herbie commonly produce: t2m, d2m, sp, u10, v10, tcc, dswrf,
    q (or q2m / sh2), blh/hpbl. Match generously by candidates.
    """
    candidates = {
        "t2m":   ["t2m", "2t"],
        "d2m":   ["d2m", "2d"],
        "sp":    ["sp", "surface_pressure"],
        "u10":   ["u10", "10u"],
        "v10":   ["v10", "10v"],
        "tcc":   ["tcc", "total_cloud_cover"],
        "dswrf": ["dswrf", "sdswrf", "ssrd"],
        "q2m":   ["q2m", "sh2", "q", "2sh"],
        "hpbl":  ["hpbl", "blh"],
    }
    present = set(ds.data_vars)
    out = {}
    for short, cands in candidates.items():
        out[short] = next((c for c in cands if c in present), None)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
