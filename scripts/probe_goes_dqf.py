#!/usr/bin/env python3
"""
probe_goes_dqf.py - what the GOES-19 quality flags mean, and what the solar
satellite arm actually received after the handoff. Read-only; run from the
repo root (~/mesonet_interpolation); a few minutes.

Background (check_goes19_cod.py, 1 Dec): GOES-19 CODC files store COD exactly as
GOES-16 does (uint16, scale 0.00244163, values to 158), but their DQF coding
differs (values 2 to 742 instead of 0 to 14), and scripts/ingest_goes.py keeps
CODC pixels only where DQF <= 1. From May 2025 the cube holds no COD at all.

Part 1. For CODC, ACMC and LSTC, one GOES-16 file (15 Mar 2025) and three
        GOES-19 files (5 Apr, 15 Jul, 15 Dec 2025) at 18 UTC: the DQF
        variable's own attributes (flag_values, flag_masks, flag_meanings),
        its dtype and value mix, the share of pixels with each bit set, and the
        share of retrieved pixels that pass the ingest's current DQF rule.
Part 2. The cube by month (15-21 UTC, every 3rd day): share of cells with a
        finite value for cod, cloud_mask, lst and swdn_proxy, and the mean of
        each *_valid array, so we know which inputs the satellite arm lost.
Part 3. The ingest's product table and DQF lines, verbatim.

Usage:
  python scripts/probe_goes_dqf.py | tee outputs/logs/probe_goes_dqf.log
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
DEFAULT_RULES = {"CODC": (["COD"], 1), "ACMC": (["BCM"], 1), "LSTC": (["LST"], 1)}
GLOBAL_KEYS = re.compile(r"version|algorithm|production|platform|title|dataset_name|maturity|processing", re.I)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text(v, n=400):
    v = np.asarray(v)
    if v.dtype.kind in "SO":
        x = v.ravel()[0] if v.size else b""
        s = x.decode(errors="replace") if isinstance(x, bytes) else str(x)
    else:
        s = str(v.ravel().tolist() if v.size > 1 else v.ravel()[0].item())
    return s if len(s) <= n else s[:n] + " ..."


def open_file(path):
    """Returns (globals, {var: (raw array, attrs)}) for the variables asked later."""
    try:
        import netCDF4
        ds = netCDF4.Dataset(path)

        def get(name):
            if name not in ds.variables:
                return None, {}
            v = ds.variables[name]
            v.set_auto_maskandscale(False)
            return np.asarray(v[:]), {k: v.getncattr(k) for k in v.ncattrs()}
        g = {k: ds.getncattr(k) for k in ds.ncattrs()}
        return g, get, ds.close, list(ds.variables)
    except ImportError:
        import h5py
        f = h5py.File(path, "r")

        def get(name):
            if name not in f:
                return None, {}
            d = f[name]
            return np.asarray(d[...]), {k: d.attrs[k] for k in d.attrs if k not in ("DIMENSION_LIST",)}
        return dict(f.attrs), get, f.close, list(f.keys())


def decode(raw, at):
    r = raw.astype(np.int64)
    if str(text(at.get("_Unsigned", ""))).lower() == "true" and raw.dtype.kind == "i":
        r = r % (1 << (8 * raw.dtype.itemsize))
    ok = np.ones(r.shape, bool)
    if "_FillValue" in at:
        ok &= r != int(np.asarray(at["_FillValue"]).ravel()[0])
    vr = at.get("valid_range")
    if vr is not None and np.asarray(vr).size == 2:
        lo, hi = [int(x) for x in np.asarray(vr).ravel()]
        if hi < lo:
            hi %= 1 << (8 * raw.dtype.itemsize)
        ok &= (r >= lo) & (r <= hi)
    sf = float(np.asarray(at.get("scale_factor", 1.0)).ravel()[0])
    ao = float(np.asarray(at.get("add_offset", 0.0)).ravel()[0])
    return np.where(ok, r * sf + ao, np.nan)


def ingest_rules(path):
    rules = {}
    if Path(path).exists():
        src = Path(path).read_text(errors="replace")
        for m in re.finditer(r'"(CODC|ACMC|LSTC)"\s*:\s*\(\s*\[([^\]]*)\]\s*,\s*"(\w+)"\s*,\s*(\d+)\s*\)', src):
            names = [x.strip().strip("'\"") for x in m.group(2).split(",") if x.strip()]
            rules[m.group(1)] = (names, int(m.group(4)))
    if not rules:
        print(f"[warn] could not parse the product table in {path}; using {DEFAULT_RULES}")
        return DEFAULT_RULES
    return rules


def part1(raw_root, rules):
    print("\n==== 1. quality flags in the raw files ====")
    index = {}
    for dp, _, fns in os.walk(raw_root):
        for fn in fns:
            m = FN_RE.search(fn) if fn.endswith(".nc") else None
            if not m or m.group(1) not in rules:
                continue
            t = (pd.Timestamp(f"{m.group(4)}-01-01", tz="UTC")
                 + pd.Timedelta(days=int(m.group(5)) - 1, hours=int(m.group(6)), minutes=int(m.group(7))))
            index[(m.group(1), t.round("h"))] = (os.path.join(dp, fn), f"G{m.group(3)}")
    wants = [pd.Timestamp(x, tz="UTC") for x in
             ("2025-03-15T18:00", "2025-04-05T18:00", "2025-07-15T18:00", "2025-12-15T18:00")]
    for prod, (cands, max_dqf) in rules.items():
        keys = [k for k in index if k[0] == prod]
        if not keys:
            print(f"\n--- {prod}: no files found")
            continue
        for w in wants:
            k = min(keys, key=lambda kk: abs(kk[1] - w))
            if abs(k[1] - w) > pd.Timedelta(days=3):
                continue
            path, plat = index[k]
            g, get, close, names = open_file(path)
            try:
                print(f"\n--- {prod} {plat} {k[1]:%Y-%m-%d %H}Z  {Path(path).name}")
                for gk, gv in g.items():
                    if GLOBAL_KEYS.search(gk):
                        print(f"  global {gk}: {text(gv, 160)}")
                var = next((c for c in cands if c in names), None)
                dq, dat = get("DQF")
                if dq is None:
                    print(f"  no DQF variable; variables: {names[:20]}")
                    continue
                print(f"  DQF dtype {dq.dtype}")
                for ak in ("long_name", "units", "valid_range", "_FillValue", "_Unsigned", "flag_values",
                           "flag_masks", "flag_meanings", "number_of_qf_values", "percent_good_quality_qf",
                           "comment"):
                    if ak in dat:
                        print(f"  DQF {ak}: {text(dat[ak])}")
                u, c = np.unique(dq, return_counts=True)
                top = np.argsort(c)[::-1][:12]
                print("  DQF values (top 12): " + " ".join(f"{int(u[i])}:{100 * c[i] / dq.size:.1f}%" for i in top))
                d = dq.astype(np.int64).ravel()
                d = d[(d != 65535) & (d != 255 if dq.dtype.itemsize == 1 else True)]
                if d.size and d.max() > 15:
                    nb = int(d.max()).bit_length()
                    print("  share of pixels with each bit set (fill excluded): "
                          + " ".join(f"b{b}:{100 * np.mean((d & (1 << b)) > 0):.0f}%" for b in range(nb)))
                if var is not None:
                    raw, at = get(var)
                    val = decode(raw, at)
                    fin = np.isfinite(val)
                    keep = fin & (dq <= max_dqf)
                    print(f"  {var}: retrieved {100 * fin.mean():.1f}% of pixels; passing the ingest rule "
                          f"DQF <= {max_dqf}: {100 * keep.mean():.1f}% of pixels "
                          f"({100 * keep.sum() / max(fin.sum(), 1):.1f}% of retrieved)")
                    if fin.any():
                        vv = val[fin]
                        print(f"  {var} decoded p50 {np.percentile(vv, 50):.3g}  p99 {np.percentile(vv, 99):.3g}"
                              + (f"; passing only: p50 {np.percentile(val[keep], 50):.3g} "
                                 f"p99 {np.percentile(val[keep], 99):.3g}" if keep.any() else ""))
                        mix = pd.Series(dq[fin].ravel()).value_counts(normalize=True).head(8)
                        print("  DQF among retrieved pixels: "
                              + " ".join(f"{int(a)}:{100 * b:.1f}%" for a, b in mix.items()))
                else:
                    print(f"  none of {cands} in the file; variables: {names[:20]}")
            finally:
                close()


def part2(zarr_path, every):
    print(f"\n==== 2. the cube by month (15-21 UTC, every {every} days) ====")
    import zarr
    root = zarr.open(str(zarr_path), mode="r")
    names = sorted(root.array_keys()) if hasattr(root, "array_keys") else list(root)
    fields = [n for n in ("cod", "cloud_mask", "lst", "swdn_proxy") if n in names]
    valids = [n for n in names if n.endswith("_valid")]
    times = pd.to_datetime(np.asarray(root["time"]), utc=True)
    rows = {}
    for d in pd.date_range(times[0].normalize(), times[-1].normalize(), freq=f"{every}D"):
        idx = np.where((times >= d + pd.Timedelta(hours=15)) & (times <= d + pd.Timedelta(hours=21)))[0]
        if idx.size == 0:
            continue
        s, e = int(idx[0]), int(idx[-1]) + 1
        r = rows.setdefault(d.strftime("%Y-%m"), {})
        for n in fields + valids:
            a = np.asarray(root[n][s:e])
            if n.endswith("_valid"):
                r.setdefault(n, []).append(float(np.mean(a > 0)))
            else:
                r.setdefault(n, []).append(float(np.mean(np.isfinite(a))))
                if n == "swdn_proxy" and np.isfinite(a).any():
                    r.setdefault("proxy_mean", []).append(float(np.nanmean(a)))
    t = pd.DataFrame({m: {k: 100 * np.mean(v) if k != "proxy_mean" else np.mean(v) for k, v in r.items()}
                      for m, r in sorted(rows.items())}).T
    t.index.name = "month"
    cols = [c for c in fields + valids + ["proxy_mean"] if c in t.columns]
    print("percent of cells finite (fields) or flagged valid (*_valid); proxy_mean in W m-2")
    print(t[cols].round(1).to_string())


def part3(ingest):
    print("\n==== 3. ingest_goes.py: product table and DQF handling ====")
    p = Path(ingest)
    if not p.exists():
        print(f"missing {p}")
        return
    lines = p.read_text(errors="replace").splitlines()
    print(f"{p} md5 {md5(p)}")
    for i, ln in enumerate(lines, 1):
        if re.search(r"DQF|max_dqf|PRODUCTS|\"(CODC|ACMC|LSTC)\"", ln):
            print(f"  {i:5d}: {ln.rstrip()[:150]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goes-raw", default="data/raw/goes")
    ap.add_argument("--zarr", default="data/cache/covariate_goes.zarr")
    ap.add_argument("--ingest", default="scripts/ingest_goes.py")
    ap.add_argument("--every-day", type=int, default=3)
    args = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    print(f"cwd: {os.getcwd()}  script md5: {md5(__file__)}")
    rules = ingest_rules(args.ingest)
    print(f"ingest rules (variable candidates, max DQF kept): {rules}")
    part1(args.goes_raw, rules)
    part2(args.zarr, args.every_day)
    part3(args.ingest)


if __name__ == "__main__":
    main()
