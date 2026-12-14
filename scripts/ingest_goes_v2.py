#!/usr/bin/env python3
"""
ingest_goes_v2.py - Part B 5d step 1: regrid GOES ABI L2 CONUS products (2 km
fixed grid) onto the 500 m LCC analysis grid, into covariate_goes.zarr.

v2 (1 Dec 2026), changed from ingest_goes.py v1 (md5 4ef18d79): the CODC
quality filter. v1 kept COD where DQF <= 1, which is "good quality" in the
GOES-16 CODC coding (bit 0 = day/night algorithm, bits 1-4 = one enumerated
quality code, 0 = good). GOES-19 CODC files use a bit field instead (one bit
per condition, bit 2 = good/degraded summary; no pixel carries 0 or 1), so v1
dropped almost every GOES-19 pixel and the cube held no COD from May 2025 on.
v2 reads each CODC file's own flag_masks / flag_values / flag_meanings and keeps
the pixels the producer marks good quality, for either coding. On GOES-16 files
this is pixel-for-pixel the v1 rule (checked by the dqf-rules gate). ACMC and
LSTC use the same DQF coding on both satellites and are unchanged.

Subcommands
-----------
probe      print structure of one file per product (verify names/attrs FIRST)
build-map  compute + cache the fixed-grid -> LCC sampling maps (per era)
regrid     hourly regrid into the zarr (resumable; --smoke for a few hours)
dqf-rules  read-only: print the CODC rules derived from each coding, gate
           them, and report by month the share of cloudy pixels each rule keeps

Named CODC rules (--codc-rule), applied to each file's own flags:
  A   producer good quality only. On GOES-19 this keeps no cloudy pixel at all
      (server run 1 Dec: 0.0% in every month), because GOES-19 marks ice phase,
      thick cloud and thin cloud as degraded causes.
  M   matched causes (recommended): reject only the causes GOES-16's good
      flag also rejected (snow/sea ice, twilight, nonconvergence, and every
      cause GOES-16 codes as invalid); accept the GOES-19-only causes glint,
      ice phase, thick cloud and thin cloud. On GOES-16 files M equals A.
  MN  M plus nonconvergence-flagged retrievals.
  B   A plus nonconvergence (kept for comparison).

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
  python scripts/ingest_goes_v2.py dqf-rules
  python scripts/ingest_goes_v2.py regrid --products CODC --overwrite \
      --start 2025-04-04T15:00 --end 2026-01-01
"""

from __future__ import annotations

import argparse
import datetime as _dt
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
#   CODC: v2 derives the rule from each file's flag attributes (see codc_rule);
#         max_dqf 1 is kept only as the GOES-16 reference the gate checks against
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


# ------------------------------------------------------- CODC quality rule

BAD_WORDS = ("degraded", "invalid", "bad", "no_retrieval")
GOES19_ONLY = ("glint", "cloud_phase", "thick_cloud", "thin_cloud")
RULES = {"A": (), "B": ("nonconvergence",), "M": GOES19_ONLY,
         "MN": GOES19_ONLY + ("nonconvergence",)}


def _attr_text(v) -> str:
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.dtype.kind in "SO":
        x = v.ravel()[0]
        return x.decode(errors="replace") if isinstance(x, bytes) else str(x)
    return str(v)


def _is_bad(meaning: str) -> bool:
    m = meaning.lower()
    return (not m.startswith("not_")) and any(w in m for w in BAD_WORDS)


def _is_summary(meaning: str) -> bool:
    """A generic good/degraded bit with no named cause (GOES-19 bit 2)."""
    return _is_bad(meaning) and "due" not in meaning.lower()


def codc_rule(attrs: dict, allow: tuple = ()):
    """Keep rule for a CODC DQF array, read from its own flag attributes.

    Returns (conds, text). conds is a list of (mask, allowed values); a pixel is
    kept when (dqf & mask) is in the allowed set for every condition (mask -1
    compares the whole value). Groups of flags whose meanings name no bad state
    (the day/night algorithm bits) impose nothing. 'allow' lists meaning
    substrings to accept as well (e.g. 'nonconvergence'); when it is used, the
    generic summary bit is not enforced, since it is set by any cause.
    """
    meanings = _attr_text(attrs.get("flag_meanings", "")).split()
    values = np.atleast_1d(np.asarray(attrs.get("flag_values", []))).astype(np.int64)
    masks = attrs.get("flag_masks")
    masks = (np.atleast_1d(np.asarray(masks)).astype(np.int64) if masks is not None
             else np.full(len(values), -1, np.int64))
    if not (len(meanings) == len(values) == len(masks)) or not meanings:
        raise ValueError(f"CODC DQF attributes do not line up: {len(meanings)} meanings, "
                         f"{len(values)} values, {len(masks)} masks")
    groups = {}
    for m, v, name in zip(masks.tolist(), values.tolist(), meanings):
        groups.setdefault(m, []).append((v, name))
    conds, text = [], []
    for m, items in groups.items():
        names = [n for _, n in items]
        if not any(_is_bad(n) for n in names):
            continue
        if allow and any(_is_summary(n) for n in names):
            text.append(f"mask {m}: summary bit not enforced ({', '.join(names)})")
            continue
        ok = {v for v, n in items if not _is_bad(n) or any(a in n.lower() for a in allow)}
        if len(ok) == len(items):
            continue
        conds.append((m, ok))
        text.append(f"mask {m}: keep {sorted(ok)} = "
                    + ", ".join(n for v, n in items if v in ok))
    if not conds:
        raise ValueError("derived CODC rule keeps everything; flag meanings not understood")
    return conds, "; ".join(text)


def apply_rule(dq: np.ndarray, conds) -> np.ndarray:
    """dq as read by xarray (float with NaN for fill) or raw integers."""
    dq = np.asarray(dq)
    fin = np.isfinite(dq) if dq.dtype.kind == "f" else np.ones(dq.shape, bool)
    d = np.where(fin, dq, -1).astype(np.int64)
    keep = fin & (d >= 0)
    for m, ok in conds:
        part = d if m == -1 else (d & m)
        keep &= np.isin(part, list(ok))
    return keep


def dqf_keep(ds, prod: str, max_dqf: int, allow: tuple = ()) -> np.ndarray:
    """Pixels to keep for one product file. CODC: rule from the file's own flags."""
    dq = ds["DQF"].values
    if prod != "CODC":
        return dq <= max_dqf          # unchanged from v1 (NaN compares False)
    conds, _ = codc_rule(ds["DQF"].attrs, allow)
    return apply_rule(dq, conds)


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

    allow = RULES[args.codc_rule] + tuple(a.lower() for a in (args.codc_allow or []))
    if "CODC" in prods:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        log = dict(root.attrs.get("cod_dqf_rule_log", {}))
        log[stamp] = {"script": "ingest_goes_v2.py", "start": args.start, "end": args.end,
                      "rule": f"{args.codc_rule}: from each file's flag attributes",
                      "allow": list(allow)}
        root.attrs["cod_dqf_rule_log"] = log
        print(f"CODC rule {args.codc_rule} from each file's flags; accepted causes={list(allow)}")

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
                    arr = np.where(dqf_keep(ds, prod, max_dqf, allow), arr, np.nan)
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


# ----------------------------------------------------------------- dqf-rules

def _index_files(prod):
    out = {}
    for f in glob.glob(str(RAW / prod / "*" / "*" / "*.nc")):
        name = Path(f).name
        try:
            s = name.split("_s")[1]
            sat = name.split("_G")[1][:2]
        except IndexError:
            continue
        out.setdefault((s[:4], s[4:7], s[7:9]), []).append((f, f"G{sat}"))
    return out


def cmd_dqf_rules(args):
    import pandas as pd
    idx = _index_files("CODC")
    if not idx:
        sys.exit(f"no CODC files under {RAW / 'CODC'}")
    names = list(RULES)
    stamps = [pd.Timestamp(f"{y}-{m:02d}-15T18:00", tz="UTC")
              for y, ms in ((2024, (3, 4, 5, 6, 7)), (2025, range(1, 13))) for m in ms]
    stamps += [pd.Timestamp(x, tz="UTC") for x in ("2025-04-03T18:00", "2025-04-05T18:00")]
    rng = np.random.default_rng(20261201)
    shown = set()
    rows = []
    vals = {(sat, r): [] for sat in ("G16", "G19") for r in names}
    bad_gate = []
    for t in sorted(stamps):
        hit = None
        for dd in range(0, 4):
            for sign in (0, 1, -1):
                tt = t + pd.Timedelta(days=sign * dd)
                k = (f"{tt.year}", f"{tt.dayofyear:03d}", f"{tt.hour:02d}")
                if k in idx:
                    hit = (tt, idx[k][0])
                    break
            if hit:
                break
        if hit is None:
            print(f"  {t:%Y-%m-%d %H}Z: no CODC file within 3 days")
            continue
        tt, (f, sat) = hit
        if f in shown:
            continue
        shown.add(f)
        ds = open_ds(f)
        at = dict(ds["DQF"].attrs)
        scheme = "bit field" if np.asarray(at.get("flag_masks", [-1])).max() <= 512 and \
            len(set(np.atleast_1d(at.get("flag_masks", [-1])).tolist())) > 3 else "enumerated"
        rules = {r: codc_rule(at, RULES[r]) for r in names}
        if (sat, scheme) not in shown:
            shown.add((sat, scheme))
            print(f"\n--- {sat} CODC DQF ({scheme} coding), from {Path(f).name}")
            print(f"  flag_meanings: {_attr_text(at.get('flag_meanings', ''))}")
            print(f"  flag_values:   {np.atleast_1d(at.get('flag_values')).tolist()}")
            print(f"  flag_masks:    {np.atleast_1d(at.get('flag_masks', [])).tolist()}")
            for r in names:
                print(f"  rule {r:<2} (accepts {list(RULES[r]) or 'nothing extra'}): {rules[r][1]}")
        dq = ds["DQF"].values
        cod = ds["COD"].values
        cloudy = np.isfinite(cod) & (np.nan_to_num(cod) > 0)
        keep = {r: apply_rule(dq, rules[r][0]) for r in names}
        pct_good = float(np.asarray(at.get("percent_good_quality_qf", np.nan)).ravel()[0])
        if sat == "G16":
            v1 = dq <= 1
            for r in ("A", "M"):
                if not np.array_equal(keep[r], v1):
                    bad_gate.append(f"{tt:%Y-%m-%d}: GOES-16 rule {r} differs from v1 on "
                                    f"{int((keep[r] != v1).sum())} pixels")
        if np.isfinite(pct_good) and abs(keep["A"].mean() - pct_good) > 0.002:
            bad_gate.append(f"{tt:%Y-%m-%d} {sat}: rule A keeps {keep['A'].mean():.4f} of pixels, "
                            f"file says percent_good_quality_qf {pct_good:.4f}")
        row = {"time": f"{tt:%Y-%m-%d %H}Z", "sat": sat, "pct_good_attr": 100 * pct_good,
               "cod_gt0": 100 * float(cloudy.mean())}
        for r in names:
            kc = keep[r] & cloudy
            row[f"cloudy_kept_{r}"] = 100 * float(kc.sum() / max(cloudy.sum(), 1))
            v = cod[kc]
            if v.size:
                vals[(sat, r)].append(v[rng.integers(0, v.size, min(v.size, 20000))])
        rows.append(row)
        ds.close()
    tab = pd.DataFrame(rows)
    print("\n% of all pixels with COD > 0 (cod_gt0) and % of those each rule keeps (cloudy_kept_*)")
    print(tab.round(2).to_string(index=False))
    g16, g19 = tab[tab["sat"] == "G16"], tab[tab["sat"] == "G19"]
    print("\nCOD of the cloudy pixels each rule keeps (pooled over the dates above)")
    print(f"  {'':<14}{'kept %':>8}{'p10':>8}{'p50':>8}{'p90':>8}{'p99':>8}")
    for sat, frame in (("G16", g16), ("G19", g19)):
        for r in (["A"] if sat == "G16" else names):
            pv = np.concatenate(vals[(sat, r)]) if vals[(sat, r)] else np.array([np.nan])
            q = np.nanpercentile(pv, [10, 50, 90, 99]) if np.isfinite(pv).any() else [np.nan] * 4
            kept = frame[f"cloudy_kept_{r}"].mean() if len(frame) else np.nan
            print(f"  {sat} rule {r:<5}{kept:>8.1f}" + "".join(f"{x:>8.2f}" for x in q))
    if len(g16) and len(g19):
        ref = g16["cloudy_kept_A"].mean()
        print(f"\nSUMMARY: GOES-16 good quality kept {ref:.1f}% of cloudy pixels; GOES-19 keeps "
              + ", ".join(f"rule {r} {g19[f'cloudy_kept_{r}'].mean():.1f}%" for r in names) + ".")
    if bad_gate:
        print("\nGATE FAILED:\n  " + "\n  ".join(bad_gate))
        sys.exit(1)
    print("\nGATE: rules A and M equal v1 on every GOES-16 file; rule A matches "
          "percent_good_quality_qf on every file (within 0.2 percentage points)")
    if args.min_cloudy_kept > 0 and len(g19):
        got = g19[f"cloudy_kept_{args.codc_rule}"].mean()
        if not got >= args.min_cloudy_kept:
            print(f"\nGATE FAILED: GOES-19 rule {args.codc_rule} keeps {got:.1f}% of cloudy pixels, "
                  f"below the {args.min_cloudy_kept:.0f}% floor; the arm would get almost no COD")
            sys.exit(1)
        print(f"GATE: GOES-19 rule {args.codc_rule} keeps {got:.1f}% of cloudy pixels "
              f"(floor {args.min_cloudy_kept:.0f}%)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe", "build-map", "regrid", "dqf-rules"])
    ap.add_argument("--products", nargs="+", default=["CODC", "ACMC", "LSTC"])
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-01-01")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-hours", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--codc-rule", choices=list(RULES), default="A",
                    help="CODC keep rule (see the docstring); regrid applies it, "
                         "dqf-rules gates it with --min-cloudy-kept")
    ap.add_argument("--codc-allow", nargs="*", default=[],
                    help="CODC: extra flagged causes to accept (meaning substrings)")
    ap.add_argument("--min-cloudy-kept", type=float, default=0.0,
                    help="dqf-rules: stop if the GOES-19 rule keeps less than this %% of cloudy pixels")
    args = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    {"probe": cmd_probe, "build-map": cmd_build_map,
     "regrid": cmd_regrid, "dqf-rules": cmd_dqf_rules}[args.cmd](args)


if __name__ == "__main__":
    main()
