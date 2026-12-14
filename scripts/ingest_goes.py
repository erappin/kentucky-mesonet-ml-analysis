#!/usr/bin/env python3
"""
ingest_goes.py - Part B 5d step 1: regrid GOES ABI L2 CONUS products (2 km
fixed grid) onto the 500 m LCC analysis grid, into covariate_goes.zarr.

Subcommands
-----------
probe      print structure of one file per product (verify names/attrs FIRST)
build-map  compute + cache the fixed-grid -> LCC sampling maps (per era)
regrid     hourly regrid into the zarr (resumable; --smoke for a few hours)

Design (PARTB_5D_INGEST_DESIGN.md): the geometry map is computed ONCE per
(projection-attrs, array-shape) hash, so GOES-16 and GOES-19 eras cache
separately and automatically. Bilinear sampling for continuous fields (COD,
LST), nearest for the categorical mask; DQF != 0 -> NaN before sampling; a
uint8 validity plane per product per hour. Missing hours are all-NaN/0.

Examples (repo root):
  python scripts/ingest_goes.py probe
  python scripts/ingest_goes.py build-map
  python scripts/ingest_goes.py regrid --smoke
  python scripts/ingest_goes.py regrid --start 2024-01-01 --end 2026-01-01
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw" / "goes"
MAP_DIR = ROOT / "data" / "cache" / "goes_maps"
ZARR = ROOT / "data" / "cache" / "covariate_goes.zarr"

# product -> (candidate primary variables, sampling mode, max acceptable DQF)
# DQF semantics differ per product (verified by probe on real files):
#   CODC: values distinguish day/night algorithm good-quality paths -> keep 0-1
#   ACMC: good/bad -> keep 0 only
#   LSTC: high/medium/low/no-retrieval -> keep 0-1 (high + medium quality)
PRODUCTS = {
    "CODC": (["COD"], "bilinear", 1),
    "ACMC": (["BCM", "ACM"], "nearest", 0),
    "LSTC": (["LST"], "bilinear", 1),
    "DSRC": (["DSR"], "bilinear", 0),   # validation-window use only (lat/lon grid)
}


def open_ds(path: str):
    import xarray as xr
    return xr.open_dataset(path, engine=None, mask_and_scale=True,
                           decode_times=False)


def first_file(product: str, pattern: str = "*/*/*.nc"):
    hits = sorted(glob.glob(str(RAW / product / pattern)))
    return hits[0] if hits else None


# ------------------------------------------------------------------- probe

def cmd_probe(args):
    for prod in args.products:
        f = first_file(prod)
        print(f"\n================ {prod}: {f}")
        if f is None:
            continue
        ds = open_ds(f)
        print("data_vars:", list(ds.data_vars))
        print("coords:   ", list(ds.coords))
        for cand, _, _dq in [PRODUCTS[prod]]:
            for v in cand:
                if v in ds:
                    print(f"primary '{v}': shape {ds[v].shape}, "
                          f"dtype {ds[v].dtype}, units {ds[v].attrs.get('units')}")
        if "goes_imager_projection" in ds:
            print("projection:", {k: ds["goes_imager_projection"].attrs.get(k)
                                  for k in ("perspective_point_height",
                                            "semi_major_axis", "semi_minor_axis",
                                            "longitude_of_projection_origin",
                                            "sweep_angle_axis")})
        elif "geospatial_lat_lon_extent" in ds or "lat" in ds.coords:
            print("lat/lon product (DSRC-style); extent attrs present:",
                  "geospatial_lat_lon_extent" in ds)
        if "DQF" in ds:
            print("DQF present:", ds["DQF"].attrs.get("flag_meanings", "")[:120])
        ds.close()


# ---------------------------------------------------------------- build-map

def proj_key(ds) -> str:
    gp = ds["goes_imager_projection"].attrs
    payload = {k: float(gp[k]) for k in ("perspective_point_height",
                                         "semi_major_axis", "semi_minor_axis",
                                         "longitude_of_projection_origin")}
    payload["sweep"] = str(gp.get("sweep_angle_axis", "x"))
    payload["shape"] = [int(ds.sizes["y"]), int(ds.sizes["x"])]
    payload["x0"] = float(ds["x"][0]); payload["dx"] = float(ds["x"][1] - ds["x"][0])
    payload["y0"] = float(ds["y"][0]); payload["dy"] = float(ds["y"][1] - ds["y"][0])
    h = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    return h, payload


def build_map_for(ds, grid) -> dict:
    """Fractional (row, col) indices into the ABI array for every LCC cell."""
    from pyproj import CRS, Transformer
    gp = ds["goes_imager_projection"].attrs
    h = float(gp["perspective_point_height"])
    geos = CRS.from_proj4(
        f"+proj=geos +h={h} +a={float(gp['semi_major_axis'])} "
        f"+b={float(gp['semi_minor_axis'])} "
        f"+lon_0={float(gp['longitude_of_projection_origin'])} "
        f"+sweep={gp.get('sweep_angle_axis', 'x')} +units=m +no_defs")
    tr = Transformer.from_crs("EPSG:4326", geos, always_xy=True)
    lon2d, lat2d = grid.lonlat_fields()         # (ny, nx) analysis-grid centers
    gx, gy = tr.transform(lon2d, lat2d)         # meters in geos projection
    sx = np.asarray(gx) / h                     # scan angle, radians
    sy = np.asarray(gy) / h
    x0, dx = float(ds["x"][0]), float(ds["x"][1] - ds["x"][0])
    y0, dy = float(ds["y"][0]), float(ds["y"][1] - ds["y"][0])
    col = (sx - x0) / dx
    row = (sy - y0) / dy
    ny, nx = int(ds.sizes["y"]), int(ds.sizes["x"])
    inside = ((col >= 0) & (col <= nx - 1) & (row >= 0) & (row <= ny - 1)
              & np.isfinite(col) & np.isfinite(row))
    return {"row": row.astype(np.float32), "col": col.astype(np.float32),
            "inside": inside, "shape": (ny, nx)}


def cmd_build_map(args):
    from src.utils.grid import GridSpec
    grid = GridSpec()
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    for prod in args.products:
        if prod == "DSRC":
            continue   # lat/lon product; handled separately at validation time
        for pattern in ("2024/0*/*.nc", "2025/2*/*.nc"):   # one G16-era, one G19-era file
            hits = sorted(glob.glob(str(RAW / prod / pattern)))
            if not hits:
                continue
            ds = open_ds(hits[0])
            key, payload = proj_key(ds)
            out = MAP_DIR / f"map_{key}.npz"
            if key in done or out.exists():
                print(f"{prod} {pattern}: map_{key} cached")
                ds.close(); done.add(key); continue
            t0 = time.time()
            m = build_map_for(ds, grid)
            np.savez_compressed(out, row=m["row"], col=m["col"],
                                inside=m["inside"],
                                meta=json.dumps(payload))
            frac = float(m["inside"].mean())
            print(f"{prod} {pattern}: built map_{key} in {time.time()-t0:.1f}s "
                  f"({frac:.1%} of analysis cells inside the product grid)")
            if frac < 0.999:
                print("  WARNING: analysis cells outside product coverage; "
                      "verify the CONUS sector covers the domain.")
            ds.close(); done.add(key)
    print(f"maps in {MAP_DIR}")


# ------------------------------------------------------------------- regrid

def bilinear(arr: np.ndarray, row: np.ndarray, col: np.ndarray,
             inside: np.ndarray) -> np.ndarray:
    out = np.full(row.shape, np.nan, dtype=np.float32)
    r = row[inside]; c = col[inside]
    r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int)
    r1 = np.minimum(r0 + 1, arr.shape[0] - 1)
    c1 = np.minimum(c0 + 1, arr.shape[1] - 1)
    fr = r - r0; fc = c - c0
    corners = np.stack([arr[r0, c0], arr[r0, c1], arr[r1, c0], arr[r1, c1]])
    weights = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc,
                        fr * (1 - fc), fr * fc])
    # NaN-aware: renormalize weights over the finite corners; NaN only when
    # all four corners are missing (validity mask records it downstream)
    finite = np.isfinite(corners)
    weights = np.where(finite, weights, 0.0)
    wsum = weights.sum(axis=0)
    num = np.nansum(np.where(finite, corners * weights, 0.0), axis=0)
    lin = np.where(wsum > 0, num / np.maximum(wsum, 1e-12), np.nan)
    out[inside] = lin
    return out


def nearest(arr: np.ndarray, row: np.ndarray, col: np.ndarray,
            inside: np.ndarray) -> np.ndarray:
    out = np.full(row.shape, np.nan, dtype=np.float32)
    r = np.rint(row[inside]).astype(int)
    c = np.rint(col[inside]).astype(int)
    out[inside] = arr[np.clip(r, 0, arr.shape[0]-1), np.clip(c, 0, arr.shape[1]-1)]
    return out


CANON_START = "2024-01-01"
CANON_END = "2026-01-01"


def cmd_regrid(args):
    import pandas as pd
    import zarr
    from src.utils.grid import GridSpec
    grid = GridSpec()
    ny, nx = grid.shape

    # CANONICAL time axis: the store is ALWAYS created full-window so smokes,
    # partial runs, and resumes share one geometry; --start/--end/--smoke only
    # select which canonical indices this run processes.
    canon = pd.date_range(pd.Timestamp(CANON_START, tz="UTC"),
                          pd.Timestamp(CANON_END, tz="UTC"),
                          freq="h", inclusive="left")
    t0 = pd.Timestamp(args.start, tz="UTC")
    t1 = pd.Timestamp(args.end, tz="UTC")
    sel = np.where((canon >= t0) & (canon < t1))[0]
    if args.smoke:
        sel = sel[:args.smoke_hours]
        print(f"[SMOKE] first {len(sel)} hours of the selection")

    prods = [p for p in args.products if p != "DSRC"]
    root = zarr.open(str(ZARR), mode="a")
    chunks = (24, 256, 256)
    names = {"CODC": "cod", "ACMC": "cloud_mask", "LSTC": "lst"}
    for prod in prods:
        nm = names[prod]
        if nm not in root:
            root.create_dataset(nm, shape=(len(canon), ny, nx), chunks=chunks,
                                dtype="f4", fill_value=np.nan)
            root.create_dataset(nm + "_valid", shape=(len(canon), ny, nx),
                                chunks=chunks, dtype="u1", fill_value=0)
        elif root[nm].shape[0] != len(canon):
            sys.exit(f"STALE STORE: {ZARR}/{nm} has time length "
                     f"{root[nm].shape[0]} != canonical {len(canon)} "
                     f"(created by an older smoke/layout). Remove the store "
                     f"and rerun:  rm -rf {ZARR}")
    if "time" not in root:
        root.create_dataset("time",
                            data=canon.tz_convert(None).to_numpy()
                                 .astype("datetime64[ns]").astype(np.int64),
                            dtype="i8")
        root.attrs["time_units"] = "ns since epoch, UTC, hourly"
        root.attrs["grid"] = "analysis LCC 500 m, GridSpec"
    elif len(root["time"]) != len(canon):
        sys.exit(f"STALE STORE: time axis length {len(root['time'])} != "
                 f"canonical {len(canon)}; rm -rf {ZARR} and rerun")

    maps = {}
    for f in sorted(MAP_DIR.glob("map_*.npz")):
        z = np.load(f, allow_pickle=False)
        maps[f.stem.split("_")[1]] = {"row": z["row"], "col": z["col"],
                                      "inside": z["inside"]}
    if not maps:
        sys.exit("no cached maps; run build-map first")

    done_marker = root.require_group("done")
    t_start = time.time()
    n_done = n_miss = 0
    corrupt = []
    for ti in sel:
        t = canon[ti]
        tag = t.strftime("%Y%m%dT%H")
        if tag in done_marker.attrs and not args.overwrite:
            continue
        doy = t.timetuple().tm_yday
        for prod in prods:
            nm = names[prod]
            hits = sorted(glob.glob(str(RAW / prod / f"{t.year}" / f"{doy:03d}"
                                        / f"*_s{t.year}{doy:03d}{t.hour:02d}*.nc")))
            if not hits:
                n_miss += 1
                continue
            try:
                ds = open_ds(hits[0])
                key, _ = proj_key(ds)
            except Exception as e:
                print(f"  CORRUPT source (treated as missing): {hits[0]} ({e})")
                corrupt.append(hits[0]); n_miss += 1
                continue
            if key not in maps:
                from src.utils.grid import GridSpec as _G
                m = build_map_for(ds, grid)
                np.savez_compressed(MAP_DIR / f"map_{key}.npz", row=m["row"],
                                    col=m["col"], inside=m["inside"],
                                    meta="built-on-the-fly")
                maps[key] = m
                print(f"  note: new projection era encountered at {tag}; "
                      f"map_{key} built and cached")
            mp = maps[key]
            cands, mode, max_dqf = PRODUCTS[prod]
            var = next((v for v in cands if v in ds), None)
            if var is None:
                ds.close(); continue
            try:
                arr = ds[var].values.astype(np.float32)
                if "DQF" in ds:
                    arr = np.where(ds["DQF"].values <= max_dqf, arr, np.nan)
            except Exception as e:
                print(f"  CORRUPT read (treated as missing): {hits[0]} ({e})")
                corrupt.append(hits[0]); n_miss += 1
                ds.close(); continue
            fld = (bilinear if mode == "bilinear" else nearest)(
                arr, mp["row"], mp["col"], mp["inside"])
            root[nm][ti] = fld
            root[nm + "_valid"][ti] = np.isfinite(fld).astype(np.uint8)
            ds.close()
        done_marker.attrs[tag] = 1
        n_done += 1
        if n_done % 100 == 0 or args.smoke:
            el = time.time() - t_start
            print(f"  {n_done} hours regridded | {el/max(n_done,1):.2f} s/hour "
                  f"| missing product-hours so far: {n_miss}")
    print(f"done: {n_done} hours ({n_miss} missing product-hours, "
          f"{len(corrupt)} corrupt files) -> {ZARR}")
    if corrupt:
        print("corrupt source files (delete + rerun fetch_goes_abi.py to retry, "
              "or leave as missing hours):")
        for c in corrupt:
            print(f"  rm {c}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe", "build-map", "regrid"])
    ap.add_argument("--products", nargs="+", default=["CODC", "ACMC", "LSTC"])
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-01-01")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-hours", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"probe": cmd_probe, "build-map": cmd_build_map,
     "regrid": cmd_regrid}[args.cmd](args)


if __name__ == "__main__":
    main()
