#!/usr/bin/env python3
"""
check_goes19_cod.py - is the GOES-19 cloud optical depth (COD) in the covariate
cube capped at 16 by the product, or by our decoding? Read-only. Run from the
repo root (~/mesonet_interpolation); takes a few minutes.

Why: in the 30 days after the 4 April 2025 handoff the cube's COD tops out at
16.0 (p99 16.000002, against about 100 before) and only 15.8% of cells carry a
retrieval (57 to 59% in the other windows). Section 5d's explanation of the
transition shock depends on which of these it is:
  (a) the GOES-19 files pack COD with a smaller range (scale_factor or
      valid_range), so thick cloud is lost in the product itself;
  (b) the files are fine and our ingest decodes or masks them wrongly;
  (c) a real change in the retrieval.

Three parts:
  1. raw CODC files, one per month at 18 UTC on the 15th (plus 3 and 5 April
     2025): the COD variable's packing attributes, the share of fill and
     out-of-range values, decoded percentiles, the share at the top value, and
     the DQF mix. Decoding here follows the file's own attributes.
  2. the cube, month by month over 2024-2025 (15-21 UTC, every second day):
     share of cells retrieved, percentiles, maximum, share at or above 15.9.
  3. the lines of our ingest code that decode COD (scale, offset, valid
     range, DQF, clipping), so (b) can be checked by reading.

Usage:
  python scripts/check_goes19_cod.py | tee outputs/logs/check_goes19_cod.log
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FN_RE = re.compile(r"OR_ABI-L2-([A-Z0-9]+)-M(\d)_G(\d{2})_s(\d{4})(\d{3})(\d{2})(\d{2})")
ATTR_KEYS = ("scale_factor", "add_offset", "valid_range", "_FillValue", "_Unsigned", "units")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scalar(v):
    v = np.asarray(v)
    if v.dtype.kind in "SO":
        x = v.ravel()[0] if v.size else b""
        return x.decode() if isinstance(x, bytes) else str(x)
    return v.ravel().tolist() if v.size > 1 else v.ravel()[0].item()


def read_var(path, name):
    """Raw stored integers (no masking or scaling) and the variable's attributes."""
    try:
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            if name not in ds.variables:
                return None, {"missing": f"{name} not in {list(ds.variables)[:12]}"}
            v = ds.variables[name]
            v.set_auto_maskandscale(False)
            return np.asarray(v[:]), {k: scalar(v.getncattr(k)) for k in v.ncattrs()}
    except ImportError:
        pass
    import h5py
    with h5py.File(path, "r") as f:
        if name not in f:
            return None, {"missing": f"{name} not in {list(f.keys())[:12]}"}
        d = f[name]
        return np.asarray(d[...]), {k: scalar(d.attrs[k]) for k in d.attrs
                                    if k in ATTR_KEYS or k in ("long_name", "flag_values", "flag_meanings")}


def decode(raw, at):
    r = raw.astype(np.int64)
    if str(at.get("_Unsigned", "")).lower() == "true" and raw.dtype.kind == "i":
        r = r % (1 << (8 * raw.dtype.itemsize))
    ok = np.ones(r.shape, bool)
    fill = at.get("_FillValue")
    if fill is not None:
        fv = int(fill) % (1 << (8 * raw.dtype.itemsize)) if raw.dtype.kind == "i" and \
            str(at.get("_Unsigned", "")).lower() == "true" else fill
        ok &= r != fv
    n_fill = int((~ok).sum())
    vr = at.get("valid_range")
    out_range = 0
    top = np.nan
    if isinstance(vr, list) and len(vr) == 2:
        lo, hi = vr
        if raw.dtype.kind == "i" and str(at.get("_Unsigned", "")).lower() == "true":
            lo, hi = lo % (1 << (8 * raw.dtype.itemsize)), hi % (1 << (8 * raw.dtype.itemsize))
        top = hi * float(at.get("scale_factor", 1.0)) + float(at.get("add_offset", 0.0))
        inr = (r >= lo) & (r <= hi)
        out_range = int((ok & ~inr).sum())
        ok &= inr
    val = r * float(at.get("scale_factor", 1.0)) + float(at.get("add_offset", 0.0))
    return np.where(ok, val, np.nan), n_fill, out_range, top


def part1_files(raw_root, months):
    print("\n==== 1. raw CODC files: packing attributes and decoded values ====")
    index = {}
    for dp, _, fns in os.walk(raw_root):
        for fn in fns:
            if not fn.endswith(".nc") or "-CODC-" not in fn:
                continue
            m = FN_RE.search(fn)
            if not m:
                continue
            t = (pd.Timestamp(f"{m.group(4)}-01-01", tz="UTC")
                 + pd.Timedelta(days=int(m.group(5)) - 1, hours=int(m.group(6)), minutes=int(m.group(7))))
            index[t.round("h")] = (os.path.join(dp, fn), f"G{m.group(3)}")
    print(f"CODC files indexed: {len(index)}")
    if not index:
        print("no CODC files found; part 1 skipped")
        return
    rows = []
    for want in months:
        near = min(index, key=lambda t: abs(t - want))
        if abs(near - want) > pd.Timedelta(days=3):
            print(f"  {want:%Y-%m-%d %H}Z: no CODC file within 3 days")
            continue
        path, plat = index[near]
        raw, at = read_var(path, "COD")
        if raw is None:
            print(f"  {near:%Y-%m-%d %H}Z {plat}: {at['missing']}")
            continue
        val, n_fill, n_out, storable = decode(raw, at)
        f = val[np.isfinite(val)]
        dq, dat = read_var(path, "DQF")
        dqf = ""
        if dq is not None:
            u, c = np.unique(dq, return_counts=True)
            dqf = " ".join(f"{int(a)}:{100 * b / dq.size:.1f}%" for a, b in zip(u, c))
        top = float(np.nanmax(f)) if f.size else float("nan")
        rows.append({"time": f"{near:%Y-%m-%d %H}Z", "sat": plat, "dtype": str(raw.dtype),
                     "scale": at.get("scale_factor"), "offset": at.get("add_offset"),
                     "valid_range": at.get("valid_range"), "fill": at.get("_FillValue"),
                     "unsigned": at.get("_Unsigned"), "max_storable": storable,
                     "pct_fill": 100 * n_fill / raw.size, "pct_out_of_range": 100 * n_out / raw.size,
                     "pct_retrieved": 100 * f.size / raw.size,
                     "p50": np.percentile(f, 50) if f.size else np.nan,
                     "p99": np.percentile(f, 99) if f.size else np.nan, "max": top,
                     "pct_at_max": 100 * float(np.mean(f >= top - 1e-6)) if f.size else np.nan,
                     "dqf": dqf, "file": Path(path).name})
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        show = t.drop(columns=["file", "dqf"]).copy()
        show["scale"] = show["scale"].map(lambda x: f"{x:.6g}" if isinstance(x, float) else x)
        print(show.round(3).to_string(index=False))
        print("max_storable = scale_factor x top of valid_range + add_offset: the largest COD the file can hold")
        print("\nDQF mix (value: share of pixels):")
        for _, r in t.iterrows():
            print(f"  {r['time']} {r['sat']}: {r['dqf']}")
    return t


def part2_cube(zarr_path, every_day):
    print("\n==== 2. covariate cube 'cod', by month (15-21 UTC, every "
          f"{every_day} days) ====")
    import zarr
    root = zarr.open(str(zarr_path), mode="r")
    print(f"arrays in the cube: {sorted(root.array_keys()) if hasattr(root, 'array_keys') else list(root)}")
    times = pd.to_datetime(np.asarray(root["time"]), utc=True)
    arr = root["cod"]
    ch = arr.chunks[0]
    rng = np.random.default_rng(20261130)
    acc = {}
    day0 = times[0].normalize()
    days = pd.date_range(day0, times[-1].normalize(), freq=f"{every_day}D")
    for d in days:
        idx = np.where((times >= d + pd.Timedelta(hours=15)) & (times <= d + pd.Timedelta(hours=21)))[0]
        if idx.size == 0:
            continue
        s, e = int(idx[0]), int(idx[-1]) + 1
        slab = np.asarray(arr[s:e])
        key = d.strftime("%Y-%m")
        a = acc.setdefault(key, {"cells": 0, "ret": 0, "hi": 0, "max": -np.inf, "sample": []})
        for h in slab:
            f = h[np.isfinite(h)]
            a["cells"] += h.size
            a["ret"] += f.size
            if f.size:
                a["hi"] += int((f >= 15.9).sum())
                a["max"] = max(a["max"], float(f.max()))
                a["sample"].append(f[rng.integers(0, f.size, 3000)])
    rows = []
    for k, a in sorted(acc.items()):
        p = np.concatenate(a["sample"]) if a["sample"] else np.array([np.nan])
        rows.append({"month": k, "pct_retrieved": 100 * a["ret"] / max(a["cells"], 1),
                     "p50": np.percentile(p, 50), "p90": np.percentile(p, 90), "p99": np.percentile(p, 99),
                     "max": a["max"], "pct_ge_15.9": 100 * a["hi"] / max(a["ret"], 1)})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    return t


def part3_code(scripts_dir):
    print("\n==== 3. our ingest code: lines that decode COD ====")
    pat = re.compile(r"scale_factor|add_offset|valid_range|_FillValue|mask_and_scale|maskandscale|"
                     r"DQF|clip\(|np\.clip|\.clip|nanmax|COD", re.I)
    me = Path(__file__).resolve()
    files = [p for p in sorted(Path(scripts_dir).glob("*.py")) + sorted(Path("src").rglob("*.py"))
             if p.resolve() != me]
    shown = 0
    for p in files:
        try:
            txt = p.read_text(errors="replace").splitlines()
        except Exception:
            continue
        if not any(("CODC" in ln or "\"cod\"" in ln or "'cod'" in ln) for ln in txt):
            continue
        hits = [(i + 1, ln.rstrip()) for i, ln in enumerate(txt) if pat.search(ln)]
        if not hits:
            continue
        print(f"\n-- {p} (md5 {md5(p)[:8]}) --")
        for i, ln in hits[:40]:
            print(f"  {i:5d}: {ln[:150]}")
        shown += 1
    if not shown:
        print("no script mentions CODC or 'cod'; point --scripts at the ingest code")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goes-raw", default="data/raw/goes")
    ap.add_argument("--zarr", default="data/cache/covariate_goes.zarr")
    ap.add_argument("--scripts", default="scripts")
    ap.add_argument("--every-day", type=int, default=2)
    args = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    print(f"cwd: {os.getcwd()}  script md5: {md5(__file__)}")
    months = [pd.Timestamp(f"2024-{m:02d}-15T18:00", tz="UTC") for m in (3, 4, 5)]
    months += [pd.Timestamp(f"2025-{m:02d}-15T18:00", tz="UTC") for m in range(1, 13)]
    months += [pd.Timestamp("2025-04-03T18:00", tz="UTC"), pd.Timestamp("2025-04-05T18:00", tz="UTC")]
    part1_files(args.goes_raw, sorted(months))
    part2_cube(args.zarr, args.every_day)
    part3_code(args.scripts)
    print("\nRead: if the GOES-19 files store COD with a top value near 16 (scale_factor x "
          "valid-range max), the cap is the product's packing; if the files decode past 16 "
          "but the cube stops at 16, the cap is ours.")


if __name__ == "__main__":
    main()
