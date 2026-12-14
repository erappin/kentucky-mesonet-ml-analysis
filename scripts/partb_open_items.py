#!/usr/bin/env python3
"""
partb_open_items.py - read-only analyses for the Paper B open items (r4 review,
2026-11-30). Run from the repo root (~/mesonet_interpolation). Every subcommand
reads existing outputs and writes only to results_partb/open_items/.

Subcommands (independent of each other; scripts/run_open_items.sh runs all):

  width90  Section 5b check. Coverage and mean width of the 90% interval by
           elevation band, from results_partb/recenter_v3/<var>/strata.csv.
  table5   Table 5 at full precision, recomputed from the goesbase/goes LOO
           parquets, gated against results_partb/solar_ab/table5.csv, the
           manuscript roundings checked, and 3-day block-bootstrap 95% CIs
           for every delta (item 7). Monthly rows support the Fig. 8 text.
  feed     Which satellite served 3 to 8 April 2025: fetch manifests, raw
           file names, and platform_ID / orbital_slot when a reader exists.
  cod2024  Item 21. The seam statistics of build_solar_proxy.py seam,
           reproduced for 2025 (gate) and repeated on the same calendar
           dates in 2024, when both windows are GOES-16.
  ckpt     Item 19. Training config of the two solar A/B checkpoints,
           any init/resume/pretrained setting, and the launcher and log lines.
  gaps     Items 2 and 3. At the synthetic-outage station-hours: the gap
           filler against persistence, diurnal persistence, the 8-neighbor
           mean, an offset-corrected neighbor mean, and the companion
           analysis (Paper A ridge stack and its two members). Writes the
           per-variable table and the normalized (unitless) Table 4.

Examples:
  python scripts/partb_open_items.py width90
  python scripts/partb_open_items.py table5 --n-boot 2000
  python scripts/partb_open_items.py gaps --cache data/cache/stations.parquet
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import re
import sys
import tempfile
import warnings
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

OUT = Path("results_partb/open_items")
NS_H = 3_600_000_000_000
NS_DAY = 24 * NS_H
NS_PER_YEAR = 365.2425 * 86400 * 1e9
SEAM = pd.Timestamp("2025-04-04T15:00", tz="UTC")
SEAM_NS = int(SEAM.value)
G19_OPERATIONAL = pd.Timestamp("2025-04-07T15:10", tz="UTC")


# ------------------------------------------------------------------ helpers

def die(msg):
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_ns(series, name):
    """Stored integers of a datetime column, rescaled to ns by magnitude.
    The unit label is ignored on purpose (us/ns trap)."""
    if series.null_count():
        die(f"{name}: {series.null_count()} null timestamps")
    raw = series.to_physical().cast(pl.Int64).to_numpy()
    mag = float(np.median(np.abs(raw)))
    for thresh, scale, unit in ((1e17, 1, "ns"), (1e14, 1_000, "us"),
                                (1e11, 1_000_000, "ms"), (1e8, 1_000_000_000, "s")):
        if mag > thresh:
            out = raw.astype(np.int64) * scale
            break
    else:
        die(f"{name}: cannot infer time unit (median magnitude {mag:.3g})")
    yrs = 1970.0 + out / NS_PER_YEAR
    if yrs.min() < 2000 or yrs.max() > 2100:
        die(f"{name}: times fall outside 2000-2100 after inferring '{unit}' "
            f"({yrs.min():.1f} to {yrs.max():.1f})")
    return out, unit


def iso(t_ns):
    return str(np.datetime64(int(t_ns), "ns"))[:16]


def write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as fh:
        df.to_csv(fh, index=False)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    print(f"wrote {path} ({len(df)} rows)")


def schema_names(path):
    lf = pl.scan_parquet(path)
    try:
        return list(lf.collect_schema().names())
    except AttributeError:
        return list(lf.schema.keys())


def scan_window(path, cols, cond, t_lo, t_hi):
    """Read cols of a large parquet for [t_lo, t_hi) ns, filtering on the stored
    integers after inferring their unit from a sample (us/ns trap safe)."""
    lf = pl.scan_parquet(path)
    _, unit = to_ns(lf.select("time").head(5000).collect()["time"], path.name)
    scale = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}[unit]
    phys = pl.col("time").to_physical()
    return (lf.select(cols)
              .filter(cond & (phys >= t_lo // scale) & (phys < -(-t_hi // scale)))
              .collect())


def round_half_up(x, nd):
    q = Decimal(1).scaleb(-nd)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def near_tie(x, nd):
    """True when x sits within 0.02 of a last-digit rounding boundary."""
    f = abs(float(x)) * 10 ** nd
    return abs((f - np.floor(f)) - 0.5) < 0.02


# ================================================================ width90

def band_key(name):
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else 10 ** 6


def cmd_width90(args):
    frames = []
    for var in args.vars:
        p = Path(args.recenter_dir) / var / "strata.csv"
        if not p.exists():
            if var == "station_pressure":
                die(f"missing {p}")
            print(f"[skip] {p} not found")
            continue
        d = pd.read_csv(p)
        need = {"method", "scheme", "stratum", "n", "coverage90", "width90"}
        miss = need - set(d.columns)
        if miss:
            die(f"{p}: missing columns {sorted(miss)}; columns are {list(d.columns)}")
        e = d[d["stratum"].astype(str).str.startswith("elev")].copy()
        if e.empty:
            die(f"{p}: no stratum starting with 'elev'; strata present: "
                f"{sorted(d['stratum'].astype(str).unique())[:30]}")
        e.insert(0, "variable", var)
        frames.append(e)
        bands = sorted(e["stratum"].unique(), key=band_key)
        unit = "hPa" if var == "station_pressure" else "deg C"
        print(f"\n== {var}: test-period coverage at nominal 90% / mean full width ({unit}) ==")
        print(f"  {'method':<18}{'scheme':<15}" + "".join(f"{b:>28}" for b in bands))
        for (m, s), g in e.groupby(["method", "scheme"], sort=False):
            cells = []
            for b in bands:
                r = g[g["stratum"] == b]
                cells.append(f"{100 * r['coverage90'].iloc[0]:6.1f}% / {r['width90'].iloc[0]:7.3f}"
                             f" n={int(r['n'].iloc[0]):<6d}" if len(r) else f"{'':>28}")
            print(f"  {m:<18}{s:<15}" + "".join(f"{c:>28}" for c in cells))

        if var == "station_pressure":
            top = bands[-1]
            hi = e[e["stratum"] == top]
            print(f"\n  Manuscript 5b coverages at '{top}' and the widths that come with them:")
            for target, what in ((69.2, "one calibration for the network, constant width"),
                                 (80.7, "calibrated within elevation bands"),
                                 (90.3, "bands plus trailing 90-day window")):
                hit = hi[np.isclose(np.round(100 * hi["coverage90"], 1), target)]
                if hit.empty:
                    print(f"    {target}% ({what}): NO row rounds to this; check the text")
                    continue
                for _, r in hit.iterrows():
                    ref = e[(e["method"] == r["method"]) & (e["scheme"] == "global")
                            & (e["stratum"] == top)]
                    rel = (f", {r['width90'] / ref['width90'].iloc[0]:.2f}x the global-scheme width"
                           if len(ref) and r["scheme"] != "global" else "")
                    print(f"    {target}% ({what}): method={r['method']} scheme={r['scheme']} "
                          f"width90={r['width90']:.3f} hPa{rel}")
        combos = Path(args.recenter_dir) / var / "combos.csv"
        if combos.exists():
            c = pd.read_csv(combos)
            if {"method", "scheme", "width90", "cov90"} <= set(c.columns):
                print(f"\n  network-wide (combos.csv): cov90 / width90")
                for _, r in c.iterrows():
                    print(f"    {r['method']:<18}{r['scheme']:<15}{100 * r['cov90']:6.1f}% / {r['width90']:.3f}")
    write_csv(pd.concat(frames, ignore_index=True), OUT / "width90_by_elevation.csv")


# ================================================================= table5

T5_MS = {  # manuscript r4: n, base, satellite, delta %, bias base, bias satellite
    "overall": (722034, 52.52, 52.01, -0.97, 0.18, 3.58),
    "GOES-16 era": (179964, 35.07, 31.93, -8.96, 0.18, 1.32),
    "GOES-19 era": (542070, 57.09, 57.07, -0.03, 0.19, 4.33),
    "DJF": (176612, 29.54, 28.37, -3.94, 0.24, 0.85),
    "MAM": (178990, 55.27, 56.23, 1.74, 0.64, 6.70),
    "JJA": (181734, 73.00, 71.88, -1.52, -0.58, 5.48),
    "SON": (184698, 40.98, 39.74, -3.02, 0.43, 1.31),
}
T5_FIELDS = (("n", 0), ("bf_base", 2), ("bf_goes", 2), ("delta_pct", 2),
             ("bias_base", 2), ("bias_goes", 2))
TEXT_5D = [  # what the section 5d prose says, for the eye check
    ("2025-01", "delta -4.5%"), ("2025-03", "delta -12.1%"),
    ("2025-05", "delta +5.6%, satellite bias about 13 W m-2"),
    ("2025-07..10", "delta -1.0 to -4.6%"), ("2025-11..12", "neutral"),
    ("shock months", "satellite bias 6 to 13"), ("recovery months", "bias 2 to 4"),
]


def load_solar(path):
    if not path.exists():
        die(f"missing {path}")
    d = pl.read_parquet(path, columns=["station_id", "time", "y_true", "y_pred"])
    t, unit = to_ns(d["time"], path.name)
    d = pl.DataFrame({"station_id": d["station_id"].cast(pl.Utf8), "t_ns": t,
                      "y_true": d["y_true"].cast(pl.Float64),
                      "y_pred": d["y_pred"].cast(pl.Float64)})
    n0 = d.height
    d = d.unique(subset=["station_id", "t_ns"], keep="last")
    print(f"  {path.name}: {n0:,} rows, time unit '{unit}'"
          + (f", {n0 - d.height} duplicate rows dropped" if d.height != n0 else ""))
    return d


def solar_strata(t_ns):
    dt = t_ns.astype("datetime64[ns]")
    yr = dt.astype("datetime64[Y]").astype(np.int64) + 1970
    if not (yr == 2025).all():
        die(f"solar parquets hold years {sorted(set(yr.tolist()))}; expected 2025 only")
    mon = dt.astype("datetime64[M]").astype(np.int64) % 12 + 1
    out = [("overall", np.ones(len(t_ns), bool)),
           ("GOES-16 era", t_ns < SEAM_NS), ("GOES-19 era", t_ns >= SEAM_NS)]
    for nm, ms in (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)),
                   ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))):
        out.append((nm, np.isin(mon, ms)))
    for m in range(1, 13):
        out.append((f"2025-{m:02d}", mon == m))
    return out


def bf_point(e, st, nst):
    n_s = np.bincount(st, minlength=nst)
    s1 = np.bincount(st, weights=e, minlength=nst)
    mean_s = np.divide(s1, n_s, out=np.zeros(nst), where=n_s > 0)
    c = e - mean_s[st]
    return float(np.sqrt(np.mean(c * c))), float(np.mean(e)), float(np.sqrt(np.mean(e * e)))


def bf_weighted(W, N, S1, S2):
    """Per-station bias-free RMSE and mean bias under block weights W."""
    n = W @ N
    s1 = W @ S1
    s2 = W @ S2
    with np.errstate(divide="ignore", invalid="ignore"):
        sse = np.where(n > 0, s2 - s1 ** 2 / np.where(n > 0, n, 1), 0.0)
    ntot = n.sum(axis=1)
    return np.sqrt(np.maximum(sse.sum(axis=1), 0.0) / ntot), s1.sum(axis=1) / ntot


def csv_stratum(name):
    s = str(name).strip().lower()
    if re.fullmatch(r"2025-\d\d", s):
        return s
    if s in ("djf", "mam", "jja", "son"):
        return s.upper()
    if "overall" in s or s in ("all", "2025"):
        return "overall"
    if "pre" in s or "16" in s:
        return "GOES-16 era"
    if "post" in s or "19" in s:
        return "GOES-19 era"
    return None


def cmd_table5(args):
    rep = Path(args.reports)
    stem = "preds_solar_radiation_2025-01-01_2026-01-01"
    print("loading the A/B predictions:")
    a = load_solar(rep / f"{stem}_goesbase.parquet")
    b = load_solar(rep / f"{stem}_goes.parquet")
    j = a.join(b.rename({"y_true": "y_true_g", "y_pred": "y_pred_g"}),
               on=["station_id", "t_ns"], how="inner")
    dy = np.abs(j["y_true"].to_numpy() - j["y_true_g"].to_numpy())
    dy = dy[np.isfinite(dy)]
    if dy.size and dy.max() > 1e-6:
        die(f"y_true differs between the arms (max |diff| {dy.max():.3g})")
    ok = np.isfinite(j.select(["y_true", "y_pred", "y_pred_g"]).to_numpy()).all(axis=1)
    j = j.filter(pl.Series(ok))
    print(f"  paired finite station-hours: {j.height:,} "
          f"(base {a.height:,}, satellite {b.height:,})")

    t = j["t_ns"].to_numpy()
    y = j["y_true"].to_numpy()
    eb = j["y_pred"].to_numpy() - y
    eg = j["y_pred_g"].to_numpy() - y
    _, st = np.unique(j["station_id"].to_numpy(), return_inverse=True)
    nst = int(st.max()) + 1
    blocks = (t - t.min()) // (args.block_days * NS_DAY)
    rng = np.random.default_rng(args.seed)

    rows = []
    for name, msk in solar_strata(t):
        n = int(msk.sum())
        if n == 0:
            continue
        bfb, bib, rb = bf_point(eb[msk], st[msk], nst)
        bfg, big, rg = bf_point(eg[msk], st[msk], nst)
        ub, bi = np.unique(blocks[msk], return_inverse=True)
        nb = len(ub)
        key = bi * nst + st[msk]

        def sums(e):
            return (np.bincount(key, weights=e, minlength=nb * nst).reshape(nb, nst),
                    np.bincount(key, weights=e * e, minlength=nb * nst).reshape(nb, nst))

        N = np.bincount(key, minlength=nb * nst).reshape(nb, nst).astype(float)
        B1, B2 = sums(eb[msk])
        G1, G2 = sums(eg[msk])
        one = np.ones((1, nb))
        chk_b, _ = bf_weighted(one, N, B1, B2)
        chk_g, _ = bf_weighted(one, N, G1, G2)
        if abs(chk_b[0] - bfb) > 1e-9 * max(1, bfb) or abs(chk_g[0] - bfg) > 1e-9 * max(1, bfg):
            die(f"{name}: block sums do not reproduce the point estimate")
        W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=args.n_boot).astype(float)
        bb, ab = bf_weighted(W, N, B1, B2)
        bg, ag = bf_weighted(W, N, G1, G2)
        d = 100.0 * (bg - bb) / bb
        dlt = 100.0 * (bfg - bfb) / bfb
        lo, hi = np.percentile(d, [2.5, 97.5])
        blo, bhi = np.percentile(ag - ab, [2.5, 97.5])
        opp = float(np.mean(d >= 0) if dlt < 0 else np.mean(d <= 0))
        rows.append({"stratum": name, "n": n, "n_blocks": nb,
                     "bf_base": bfb, "bf_goes": bfg, "delta_pct": dlt,
                     "delta_lo": lo, "delta_hi": hi, "share_opposite_sign": opp,
                     "bias_base": bib, "bias_goes": big,
                     "bias_diff_lo": blo, "bias_diff_hi": bhi,
                     "rmse_base": rb, "rmse_goes": rg})
    res = pd.DataFrame(rows)

    # gate against the archived table5.csv
    p5 = Path(args.table5)
    if p5.exists():
        c = pd.read_csv(p5)
        cols = {"n": "n", "bf_base": "bf_rmse_base", "bf_goes": "bf_rmse_goes",
                "bias_base": "bias_base", "bias_goes": "bias_goes"}
        miss = [v for v in cols.values() if v not in c.columns] + \
               (["stratum"] if "stratum" not in c.columns else [])
        if miss:
            print(f"[warn] {p5} lacks {miss}; columns {list(c.columns)}; gate skipped")
        else:
            c["key"] = c["stratum"].map(csv_stratum)
            bad, matched = [], 0
            for _, r in res.iterrows():
                cc = c[c["key"] == r["stratum"]]
                if cc.empty:
                    continue
                matched += 1
                cc = cc.iloc[0]
                if int(cc["n"]) != int(r["n"]):
                    bad.append(f"{r['stratum']}: n {int(cc['n'])} in csv vs {int(r['n'])} recomputed")
                for f in ("bf_base", "bf_goes", "bias_base", "bias_goes"):
                    if abs(float(cc[cols[f]]) - float(r[f])) > 0.006:
                        bad.append(f"{r['stratum']}: {f} {float(cc[cols[f]]):.4f} in csv "
                                   f"vs {float(r[f]):.4f} recomputed")
            if matched == 0 or not (c["key"] == "overall").any():
                die(f"{p5}: could not match strata {list(c['stratum'])}")
            if bad:
                die("recomputed Table 5 disagrees with table5.csv:\n  " + "\n  ".join(bad))
            print(f"\nGATE: recomputation matches {p5} on {matched} strata")
    else:
        print(f"[warn] {p5} not found; gate against the archived table skipped")

    print("\n== Table 5 at full precision with 3-day block-bootstrap 95% CIs "
          f"({args.n_boot} replicates, seed {args.seed}) ==")
    print(f"{'stratum':<13}{'n':>8}{'blk':>5}{'base':>10}{'sat':>10}{'delta%':>9}"
          f"{'95% CI':>18}{'opp':>6}{'bias b':>9}{'bias s':>9}{'bias diff CI':>18}")
    for _, r in res.iterrows():
        print(f"{r['stratum']:<13}{r['n']:>8d}{r['n_blocks']:>5d}{r['bf_base']:>10.4f}"
              f"{r['bf_goes']:>10.4f}{r['delta_pct']:>9.3f}"
              f"{'[' + format(r['delta_lo'], '.2f') + ', ' + format(r['delta_hi'], '.2f') + ']':>18}"
              f"{r['share_opposite_sign']:>6.3f}{r['bias_base']:>9.4f}{r['bias_goes']:>9.4f}"
              f"{'[' + format(r['bias_diff_lo'], '.2f') + ', ' + format(r['bias_diff_hi'], '.2f') + ']':>18}")
    print("opp = share of replicates on the other side of zero. CIs resample whole "
          "3-day blocks of all stations, so they keep both serial and cross-station "
          "correlation. Monthly CIs rest on about 10 blocks and are rough.")

    print("\n== Manuscript Table 5 against round-half-up of the full-precision values ==")
    fixes = 0
    for name, ms in T5_MS.items():
        r = res[res["stratum"] == name]
        if r.empty:
            print(f"  {name}: not computed")
            continue
        r = r.iloc[0]
        for (f, nd), shown in zip(T5_FIELDS, ms):
            full = float(r[f])
            want = round_half_up(full, nd)
            flag = "ok" if abs(want - shown) < 10 ** (-nd) / 2 else "FIX"
            tie = "  (near a rounding boundary)" if nd and near_tie(full, nd) else ""
            if flag == "FIX" or tie:
                print(f"  {name:<12} {f:<10} full={full:.6f} shown={shown} "
                      f"correct={want:.{nd}f}  {flag}{tie}")
            fixes += flag == "FIX"
    print(f"  {fixes} cell(s) to change; all other cells round correctly.")

    print("\n== Section 5d text, for checking against the monthly rows above ==")
    for k, v in TEXT_5D:
        print(f"  {k:<16} text says: {v}")
    write_csv(res, OUT / "table5_fullprec_bootstrap.csv")


# =================================================================== feed

FN_RE = re.compile(r"OR_ABI-L2-([A-Z0-9]+)-M(\d)_G(\d{2})_s(\d{4})(\d{3})(\d{2})(\d{2})")


def fn_hour(m):
    yr, doy, hh, mm = int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7))
    t = pd.Timestamp(f"{yr}-01-01", tz="UTC") + pd.Timedelta(days=doy - 1, hours=hh, minutes=mm)
    return t.round("h")


def nc_attrs(path):
    keys = ("platform_ID", "orbital_slot", "production_site", "dataset_name")
    try:
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            return {k: str(getattr(ds, k)) for k in keys if k in ds.ncattrs()}
    except ImportError:
        pass
    except Exception as exc:
        return {"error": str(exc)[:80]}
    try:
        import h5py
        with h5py.File(path, "r") as f:
            out = {}
            for k in keys:
                if k in f.attrs:
                    v = f.attrs[k]
                    out[k] = v.decode() if isinstance(v, bytes) else str(v)
            return out
    except ImportError:
        return {"note": "no netCDF4 or h5py in this env"}
    except Exception as exc:
        return {"error": str(exc)[:80]}


def cmd_feed(args):
    root = Path(args.goes_raw)
    if not root.is_dir():
        die(f"missing {root}")
    w0, w1 = pd.Timestamp("2025-04-03T00:00", tz="UTC"), pd.Timestamp("2025-04-09T00:00", tz="UTC")
    s0, s1 = w0.strftime("%Y-%m-%dT%H"), (w1 - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H")

    # 1) fetch manifests: the bucket that served each (hour, product)
    mans = sorted(root.rglob("manifest_*.csv"))
    print(f"manifests: {len(mans)} under {root}")
    man = {}
    for mp in mans:
        try:
            d = pd.read_csv(mp, dtype=str)
        except Exception as exc:
            print(f"  [skip] {mp.name}: {exc}")
            continue
        if not {"hour", "product", "bucket", "key", "status"} <= set(d.columns):
            print(f"  [skip] {mp.name}: columns {list(d.columns)}")
            continue
        d = d[(d["hour"] >= s0) & (d["hour"] <= s1)]
        for _, r in d.iterrows():  # later manifests win
            if r["status"] in ("downloaded", "exists") or (r["hour"], r["product"]) not in man:
                g = re.search(r"_G(\d{2})_", str(r["key"]))
                man[(r["hour"], r["product"])] = (r["bucket"], f"G{g.group(1)}" if g else "-", r["status"])

    # 2) the files on disk
    disk = {}
    first = {}
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if not fn.endswith(".nc"):
                continue
            m = FN_RE.search(fn)
            if not m:
                continue
            h = fn_hour(m)
            if not (w0 <= h < w1):
                continue
            k = (h.strftime("%Y-%m-%dT%H"), m.group(1))
            disk.setdefault(k, set()).add(f"G{m.group(3)}")
            first.setdefault((h.strftime("%Y-%m-%d"), m.group(1), f"G{m.group(3)}"), os.path.join(dp, fn))
    print(f"raw files in the window: {sum(len(v) for v in disk.values())}")
    if not man and not disk:
        die("no manifest rows and no raw files for 3-8 April 2025")

    prods = [p for p in args.products if any(k[1] == p for k in list(man) + list(disk))]
    rows = []
    for h in pd.date_range(w0, w1 - pd.Timedelta(hours=1), freq="h"):
        hs = h.strftime("%Y-%m-%dT%H")
        for p in prods:
            mb = man.get((hs, p), ("-", "-", "-"))
            rows.append({"hour": hs, "product": p, "manifest_bucket": mb[0],
                         "manifest_platform": mb[1], "manifest_status": mb[2],
                         "disk_platforms": "+".join(sorted(disk.get((hs, p), []))) or "-"})
    feed = pd.DataFrame(rows)
    feed["platform"] = np.where(feed["disk_platforms"] != "-", feed["disk_platforms"],
                                feed["manifest_platform"])
    feed["date"] = feed["hour"].str[:10]
    print("\n== hours per platform, by UTC day and product (disk first, manifest if no file) ==")
    print("'-' = no file for that hour (CODC is daytime only, so about 11 night hours a day)")
    tab = feed.groupby(["date", "product", "platform"]).size().unstack(fill_value=0)
    print(tab.to_string())
    seam_h, op_h = SEAM.strftime("%Y-%m-%dT%H"), G19_OPERATIONAL.strftime("%Y-%m-%dT%H")
    win = feed[(feed["hour"] >= seam_h) & (feed["hour"] < op_h)]
    print(f"\n== 4 Apr 15Z to 7 Apr 15Z (fetch cutover to GOES-19 declared operational) ==")
    print(win.groupby(["product", "platform"]).size().to_string())
    conflict = feed[(feed["manifest_platform"] != "-") & (feed["disk_platforms"] != "-")
                    & (feed["manifest_platform"] != feed["disk_platforms"])]
    if len(conflict):
        print(f"\n[note] {len(conflict)} hour-products where the manifest and the disk disagree:")
        print(conflict.head(12).to_string(index=False))
    print("\n== file attributes, one file per day, product and platform ==")
    for (day, p, plat), fp in sorted(first.items()):
        if p in prods:
            print(f"  {day} {p:<5} {plat}: {nc_attrs(fp)}  {Path(fp).name}")
    write_csv(feed.drop(columns=["date"]), OUT / "goes_feed_2025-04-03_08.csv")


# ================================================================ cod2024

SEAM_REF_2025 = {"cod": {"pre": (9.36, 9.19), "post": (5.35, 2.93)},
                 "swdn_proxy": {"pre": (132.4, None), "post": (171.0, None)}}


def seam_exact(root, times, center, name):
    """build_solar_proxy.py seam, verbatim method: about 240 evenly strided hours
    per 30-day window; per hour the mean and SD over finite cells; then the
    average of those over hours."""
    pre = (times >= center - pd.Timedelta(days=30)) & (times < center)
    post = (times >= center) & (times < center + pd.Timedelta(days=30))
    res = {}
    for lab, sel in (("pre", pre), ("post", post)):
        idx = np.where(sel)[0]
        if idx.size == 0:
            die(f"no zarr hours in the {lab} window around {center}")
        vals = []
        for ti in idx[:: max(1, len(idx) // 240)]:
            a = np.asarray(root[name][ti])
            a = a[np.isfinite(a)]
            if a.size:
                vals.append([a.mean(), a.std(), a.size])
        v = np.array(vals)
        res[lab] = (float(np.mean(v[:, 0])), float(np.mean(v[:, 1])), len(v))
    return res


def window_full(root, times, t0, t1, name, rng):
    """Every hour of the window, read in chunk-aligned slabs."""
    idx = np.where((times >= t0) & (times < t1))[0]
    if idx.size == 0 or not np.all(np.diff(idx) == 1):
        die(f"{name}: window {t0}..{t1} is empty or not contiguous in the zarr")
    arr = root[name]
    ch = arr.chunks[0]
    means, sds, cover, sample = [], [], [], []
    s = int(idx[0])
    end = int(idx[-1]) + 1
    while s < end:
        e = min(end, (s // ch + 1) * ch)
        slab = np.asarray(arr[s:e])
        for a in slab:
            f = a[np.isfinite(a)]
            if f.size:
                means.append(f.mean())
                sds.append(f.std())
                cover.append(f.size / a.size)
                sample.append(f[rng.integers(0, f.size, 4000)])
        s = e
    pooled = np.concatenate(sample)
    p50, p90, p99 = np.percentile(pooled, [50, 90, 99])
    return {"hours": len(means), "mean": float(np.mean(means)), "sd": float(np.mean(sds)),
            "cover": float(np.mean(cover)), "p50": float(p50), "p90": float(p90), "p99": float(p99)}


def cmd_cod2024(args):
    import zarr
    root = zarr.open(str(args.zarr), mode="r")
    times = pd.to_datetime(np.asarray(root["time"]), utc=True)
    if times.year.min() < 2000 or times.year.max() > 2100:
        die(f"zarr time axis decodes to years {times.year.min()}..{times.year.max()}")
    names = [n for n in ("cod", "swdn_proxy") if n in root]
    if "cod" not in names:
        die(f"no 'cod' array in {args.zarr}")
    print(f"zarr: {args.zarr}  hours {times[0]} .. {times[-1]}  arrays used: {names}")
    c25, c24 = SEAM, SEAM - pd.DateOffset(years=1)

    print("\n== the seam method (build_solar_proxy.py seam), reproduced for 2025 ==")
    ex = {}
    for yr, cen in ((2025, c25), (2024, c24)):
        for nm in names:
            ex[(yr, nm)] = seam_exact(root, times, cen, nm)
    bad = []
    for nm in names:
        for lab in ("pre", "post"):
            m_ref, sd_ref = SEAM_REF_2025[nm][lab]
            m, sd, _ = ex[(2025, nm)][lab]
            tol = 0.006 if nm == "cod" else 0.051
            if abs(m - m_ref) > tol or (sd_ref is not None and abs(sd - sd_ref) > tol):
                bad.append(f"{nm} {lab}: mean {m:.3f} sd {sd:.3f} vs recorded {m_ref} / {sd_ref}")
    if bad and not args.no_gate:
        die("the 2025 seam numbers do not reproduce (cube changed since the seam run?):\n  "
            + "\n  ".join(bad) + "\nrerun with --no-gate to compare anyway")
    print("GATE: 2025 seam statistics reproduce" if not bad else
          "[warn] gate bypassed:\n  " + "\n  ".join(bad))

    print(f"\n{'':<24}{'pre: 30 d before':>22}{'post: 30 d after':>22}{'post/pre':>10}")
    for nm in names:
        for yr in (2024, 2025):
            pr, po = ex[(yr, nm)]["pre"], ex[(yr, nm)]["post"]
            gen = "G16 | G16" if yr == 2024 else "G16 | G19"
            print(f"{nm + ' mean ' + str(yr):<24}{pr[0]:>22.2f}{po[0]:>22.2f}{po[0] / pr[0]:>10.2f}")
            print(f"{nm + ' sd   ' + str(yr):<24}{pr[1]:>22.2f}{po[1]:>22.2f}{po[1] / pr[1]:>10.2f}"
                  f"   ({gen}, {pr[2]}/{po[2]} sampled hours)")
    print("centers: 2025-04-04T15Z and 2024-04-04T15Z; identical hour-of-day sampling.")

    print("\n== every hour of each window (robustness), cloud optical depth ==")
    rng = np.random.default_rng(args.seed)
    rows = []
    for yr, cen in ((2024, c24), (2025, c25)):
        for lab, t0, t1 in (("pre", cen - pd.Timedelta(days=30), cen),
                            ("post", cen, cen + pd.Timedelta(days=30))):
            r = window_full(root, times, t0, t1, "cod", rng)
            r.update({"year": yr, "window": lab, "start": str(t0)[:16], "end": str(t1)[:16]})
            rows.append(r)
            print(f"  {yr} {lab:<5} {r['hours']:4d} h  mean {r['mean']:6.2f}  sd {r['sd']:6.2f}  "
                  f"p50 {r['p50']:6.2f}  p90 {r['p90']:6.2f}  p99 {r['p99']:7.2f}  "
                  f"retrieved {100 * r['cover']:5.1f}% of cells")
    full = pd.DataFrame(rows)
    s24 = full.query("year == 2024")["sd"].to_numpy()
    s25 = full.query("year == 2025")["sd"].to_numpy()
    print(f"\n  SD ratio post/pre: 2024 {s24[1] / s24[0]:.2f}  2025 {s25[1] / s25[0]:.2f}")
    print("  Read: a 2024 ratio near 1 says the 2025 drop is not the season; a 2024 "
          "ratio near the 2025 one says the season alone could produce it.")
    ex_rows = [{"year": yr, "array": nm, "window": lab, "mean": v[0], "sd": v[1], "hours": v[2]}
               for (yr, nm), d in ex.items() for lab, v in d.items()]
    write_csv(pd.DataFrame(ex_rows), OUT / "cod_seam_2024_vs_2025.csv")
    write_csv(full, OUT / "cod_seam_allhours.csv")


# =================================================================== ckpt

VERDICT_KEYS = ("resume", "pretrain", "finetune", "fine_tune", "warm_start", "restore",
                "init_from", "init_ckpt", "init_checkpoint", "init_weights", "init_path",
                "load_ckpt", "load_checkpoint", "load_weights", "from_ckpt", "parent")
INIT_RE = re.compile(r"init|resume|pretrain|finetune|fine_tune|warm|load|restore|from_ckpt|"
                     r"checkpoint|weights|parent", re.I)


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return None

    def __setstate__(self, state):
        pass


class _ConfigUnpickler(pickle.Unpickler):
    """Reads a torch zip checkpoint's pickle without torch: tensors become None."""
    SAFE = ("builtins", "collections", "argparse", "pathlib", "datetime", "numpy", "_codecs", "copyreg")

    def find_class(self, module, name):
        if module.split(".")[0] in self.SAFE:
            return super().find_class(module, name)
        return _Stub

    def persistent_load(self, pid):
        return None


def load_ckpt(path):
    try:
        import torch
        try:
            return torch.load(path, map_location="cpu", weights_only=True), "torch (weights_only)"
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False), "torch (full unpickle)"
    except ImportError:
        pass
    with zipfile.ZipFile(path) as z:
        pk = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not pk:
            die(f"{path}: no data.pkl inside; cannot read without torch")
        with z.open(pk[0]) as fh:
            return _ConfigUnpickler(fh).load(), "zip+pickle (no torch)"


def joined_lines(text):
    out, buf = [], ""
    for ln in text.splitlines():
        if ln.rstrip().endswith("\\"):
            buf += ln.rstrip()[:-1] + " "
        else:
            out.append(buf + ln)
            buf = ""
    return out


def cmd_ckpt(args):
    cfgs = {}
    for p in (Path(args.ckpt_base), Path(args.ckpt_goes)):
        if not p.exists():
            die(f"missing {p}")
        obj, how = load_ckpt(p)
        if not isinstance(obj, dict):
            die(f"{p}: top level is {type(obj).__name__}, not a dict")
        top = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else type(v).__name__)
               for k, v in obj.items()}
        cfg = obj.get("config")
        if cfg is not None and not isinstance(cfg, dict):
            cfg = vars(cfg) if hasattr(cfg, "__dict__") else {"_repr": repr(cfg)}
        cfgs[p.name] = cfg or {}
        print(f"\n== {p}  (md5 {md5(p)}, read via {how}) ==")
        print(f"  top-level keys: {top}")
        hits = {k: v for k, v in (cfg or {}).items() if INIT_RE.search(str(k))}
        print(f"  config keys naming init/resume/pretrained/load: {hits if hits else 'none'}")
        tops = {k: v for k, v in top.items() if INIT_RE.search(str(k))}
        if tops:
            print(f"  top-level keys of that kind: {tops}")

    a, b = list(cfgs.values())
    keys = sorted(set(a) | set(b), key=str)
    diff = {k: (a.get(k), b.get(k)) for k in keys if str(a.get(k)) != str(b.get(k))}
    print(f"\n== config differences between the arms ({len(diff)} keys) ==")
    for k, (va, vb) in diff.items():
        print(f"  {k}: base={va!r}  satellite={vb!r}")

    tr = Path("scripts/train_unet_ddp.py")
    if tr.exists():
        opts = [ln.strip() for ln in tr.read_text(errors="replace").splitlines()
                if "add_argument" in ln and INIT_RE.search(ln)]
        print(f"\n== {tr}: argparse options about init/resume/loading ==")
        print("  " + ("\n  ".join(opts) if opts else "none"))
    for sh in sorted(set(glob.glob("scripts/run_solar_ab*.sh") + glob.glob("scripts/run_5d_pipeline*.sh")
                         + glob.glob("run_solar_ab*.sh") + glob.glob("run_5d_pipeline*.sh"))):
        lines = [ln.strip() for ln in joined_lines(Path(sh).read_text(errors="replace"))
                 if "train_unet" in ln and not ln.strip().startswith("#")]
        print(f"\n== {sh}: training command lines ==")
        print("  " + ("\n  ".join(lines) if lines else "none"))
    logs = sorted(set(glob.glob("outputs/**/train_[AB]_*.log", recursive=True)
                      + glob.glob("results_partb/**/train_[AB]_*.log", recursive=True)
                      + glob.glob("train_[AB]_*.log") + glob.glob("logs/train_[AB]_*.log")))
    for lg in logs:
        txt = Path(lg).read_text(errors="replace").splitlines()
        hits = [ln for ln in txt if re.search(r"resum|init|load|pretrain|checkpoint|from ", ln, re.I)]
        print(f"\n== {lg}: first lines, then lines mentioning init/resume/load ==")
        for ln in txt[:4]:
            print(f"  | {ln[:160]}")
        for ln in hits[:12]:
            print(f"  > {ln[:160]}")
    if not logs:
        print("\n[note] no train_A_*.log / train_B_*.log found under outputs/, results_partb/ or the root")

    set_init = {}
    for nm, cfg in cfgs.items():
        for k, v in cfg.items():
            if any(w in str(k).lower() for w in VERDICT_KEYS) and \
                    str(v) not in ("None", "False", "", "0", "none", "0.0"):
                set_init.setdefault(nm, {})[k] = v
    print("\n== reading for item 19 ==")
    if set_init:
        print(f"  init/resume/load settings are SET: {set_init}")
        print("  If one names a production checkpoint, 'from the production configuration' "
              "means fine-tuned from production weights; say so in 5d.")
    else:
        print("  No init/resume/pretrained/load setting is set in either config.")
        print("  Both arms were trained from random initialization with the production "
              "hyperparameters; 5d can say 'trained from scratch with the production "
              "configuration'. Confirm against the launcher lines above.")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "solar_ab_checkpoint_configs.json", "w") as fh:
        json.dump({k: {kk: str(vv) for kk, vv in v.items()} for k, v in cfgs.items()}, fh, indent=1)
    print(f"wrote {OUT / 'solar_ab_checkpoint_configs.json'}")


# =================================================================== gaps

CORRECT_SIG = {"VEST": 41_669, "CROP": 42_186}
DEFECT_SIG = {"VEST": 43_763, "CROP": 43_824}
CACHE_OF = {"air_temperature": "T", "dew_point": "Td", "relative_humidity": "RH",
            "station_pressure": "P_sta", "precip": "precip", "solar_radiation": "swdn",
            "wind_speed": "ws10", "wind_gust": "wgust"}
EXPECT_STACK_RMSE = {"air_temperature": 0.753, "station_pressure": 0.780}
ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
UNIT_CANDS = [(1.0, 0.0, "same units"), (1.0, 273.15, "deg C -> K"), (1.0, -273.15, "K -> deg C"),
              (100.0, 0.0, "x100"), (0.01, 0.0, "x0.01"), (10.0, 0.0, "x10"), (0.1, 0.0, "x0.1"),
              (25.4, 0.0, "in -> mm"), (1 / 25.4, 0.0, "mm -> in")]
BASELINES = ["persist", "diurnal", "nbr", "nbr_offset", "stack", "lgbm", "hrrr"]
LABEL = {"persist": "persistence (last value)", "diurnal": "diurnal persistence",
         "nbr": "8-neighbor mean", "nbr_offset": "neighbor mean + 72 h offset",
         "stack": "companion analysis (stack)", "lgbm": "analysis tree member",
         "hrrr": "analysis U-Net member"}
PERSIST_MAX_H = 168
CTX_H = 72


def check_cache_pin(cache):
    agg = (pl.scan_parquet(cache)
             .filter((pl.col("variable") == "precip") & pl.col("is_valid")
                     & pl.col("station_id").cast(pl.Utf8).is_in(list(CORRECT_SIG)))
             .group_by("station_id").agg(pl.len().alias("n")).collect())
    got = {str(r["station_id"]): int(r["n"]) for r in agg.to_dicts()}
    if got == DEFECT_SIG:
        die(f"{cache} carries the DEFECTIVE precip signature {got}")
    if got != CORRECT_SIG:
        die(f"{cache} precip signature {got} is not the corrected {CORRECT_SIG}")
    print(f"cache pin ok: {cache} (precip signature {got})")


def neighbors(sites_csv, stations, k):
    m = pd.read_csv(sites_csv)
    idc = [c for c in m.columns if "station" in c.lower() or c.lower() in ("stid", "site_id", "id")][0]
    latc = [c for c in m.columns if "lat" in c.lower()][0]
    lonc = [c for c in m.columns if "lon" in c.lower()][0]
    m = m.rename(columns={idc: "sid", latc: "lat", lonc: "lon"})
    m["sid"] = m["sid"].astype(str)
    from scipy.spatial import cKDTree
    m = m[m["sid"].isin(stations)].reset_index(drop=True)
    ll = np.deg2rad(m[["lat", "lon"]].to_numpy(float))
    pts = np.c_[np.cos(ll[:, 0]) * np.cos(ll[:, 1]),
                np.cos(ll[:, 0]) * np.sin(ll[:, 1]), np.sin(ll[:, 0])]
    _, idx = cKDTree(pts).query(pts, k=min(k + 1, len(m)))
    pos = {s: i for i, s in enumerate(stations)}
    nb = np.full((len(stations), k), -1, np.int64)
    for i in range(len(m)):
        js = [pos[m["sid"].iloc[j]] for j in np.atleast_1d(idx[i]) if j != i][:k]
        nb[pos[m["sid"].iloc[i]], :len(js)] = js
    missing = sorted(set(stations) - set(m["sid"]))
    print(f"neighbors: {len(m)} of {len(stations)} stations located in {sites_csv}"
          + (f"; no coordinates for {missing[:10]}" if missing else ""))
    return nb


def gather_nbr(V, h, v, s, nb):
    ids = nb[s]
    vals = V[h[:, None], v[:, None], np.where(ids >= 0, ids, 0)]
    vals = np.where(ids >= 0, vals, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(vals, axis=1)


def load_preds(reports, var, year, tag):
    p = Path(reports) / f"preds_{var}_{year}-01-01_{year + 1}-01-01_{tag}.parquet"
    d = pl.read_parquet(p, columns=["station_id", "time", "y_true", "y_pred"])
    t, unit = to_ns(d["time"], p.name)
    d = pl.DataFrame({"station_id": d["station_id"].cast(pl.Utf8), "t_ns": t,
                      "y_true": d["y_true"].cast(pl.Float64),
                      f"pred_{tag}": d["y_pred"].cast(pl.Float64)})
    return d.unique(subset=["station_id", "t_ns"], keep="last")


def paper_a(reports, var, year):
    a = load_preds(reports, var, year, "lgbm")
    b = load_preds(reports, var, year, "hrrr")
    j = a.join(b.rename({"y_true": "y_true_b"}), on=["station_id", "t_ns"], how="inner")
    dy = np.abs(j["y_true"].to_numpy() - j["y_true_b"].to_numpy())
    dy = dy[np.isfinite(dy)]
    if dy.size and dy.max() > 1e-3:
        die(f"{var} {year}: y_true disagrees between lgbm and hrrr (max {dy.max():.3g})")
    j = j.drop("y_true_b")
    ok = np.isfinite(j.select(["y_true", "pred_lgbm", "pred_hrrr"]).to_numpy()).all(axis=1)
    return j.filter(pl.Series(ok))


def companion_analysis(reports, var):
    """2025: ridge fit on 2024 LOO, as in Paper A. 2024: out-of-fold by station
    group with the alpha chosen on 2024."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    p24, p25 = paper_a(reports, var, 2024), paper_a(reports, var, 2025)
    X24 = p24.select(["pred_lgbm", "pred_hrrr"]).to_numpy()
    y24 = p24["y_true"].to_numpy()
    g24 = p24["station_id"].to_numpy()
    ns = min(5, len(np.unique(g24)))
    best_a, best = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for al in ALPHAS:
            se = []
            for tr, va in GroupKFold(n_splits=ns).split(X24, y24, g24):
                se.append((Ridge(alpha=al).fit(X24[tr], y24[tr]).predict(X24[va]) - y24[va]) ** 2)
            mse = float(np.mean(np.concatenate(se)))
            if mse < best - 1e-12:
                best_a, best = al, mse
        model = Ridge(alpha=best_a).fit(X24, y24)
        oof = np.full(len(y24), np.nan)
        for tr, va in GroupKFold(n_splits=ns).split(X24, y24, g24):
            oof[va] = Ridge(alpha=best_a).fit(X24[tr], y24[tr]).predict(X24[va])
    X25 = p25.select(["pred_lgbm", "pred_hrrr"]).to_numpy()
    s25 = model.predict(X25)
    rmse25 = float(np.sqrt(np.mean((s25 - p25["y_true"].to_numpy()) ** 2)))
    print(f"  {var}: alpha {best_a}, weights {np.round(model.coef_, 4).tolist()}, "
          f"2025 stack RMSE {rmse25:.4f} over {p25.height:,} station-hours")
    if var in EXPECT_STACK_RMSE and abs(rmse25 - EXPECT_STACK_RMSE[var]) > 0.0015:
        die(f"{var}: 2025 stack RMSE {rmse25:.4f} does not reproduce Paper A "
            f"({EXPECT_STACK_RMSE[var]})")
    return pl.concat([p24.with_columns(pl.Series("pred_stack", oof)),
                      p25.with_columns(pl.Series("pred_stack", s25))])


def scores(e):
    if e.size == 0:
        return dict(n=0, bias=np.nan, bf=np.nan, rmse=np.nan, mae=np.nan)
    b = float(e.mean())
    return dict(n=int(e.size), bias=b, bf=float(np.sqrt(np.mean((e - b) ** 2))),
                rmse=float(np.sqrt(np.mean(e * e))), mae=float(np.mean(np.abs(e))))


def gap_boot_ratio(gid, ef, es, rng, n_boot):
    ug, gi = np.unique(gid, return_inverse=True)
    G = len(ug)
    if G < 5:
        return np.nan, np.nan, G
    n = np.bincount(gi, minlength=G).astype(float)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(float)
    N = W @ n

    def bf(e):
        s1 = W @ np.bincount(gi, weights=e, minlength=G)
        s2 = W @ np.bincount(gi, weights=e * e, minlength=G)
        return np.sqrt(np.maximum(s2 / N - (s1 / N) ** 2, 0.0))

    lo, hi = np.percentile(bf(ef) / bf(es), [2.5, 97.5])
    return float(lo), float(hi), G


def cmd_gaps(args):
    cache, gd = Path(args.cache), Path(args.gapdir)
    for p in (cache, gd / "truth.parquet", gd / "sandbox_gapfilled.parquet", Path(args.sites_csv)):
        if not p.exists():
            die(f"missing {p}")
    check_cache_pin(cache)

    # ---- truth slots and the filler's values
    tr = pl.read_parquet(gd / "truth.parquet")
    need = {"station_id", "time", "variable", "value", "gap_id", "cls", "dur_h"}
    if need - set(tr.columns):
        die(f"truth.parquet lacks {sorted(need - set(tr.columns))}")
    t_tr, unit = to_ns(tr["time"], "truth.parquet")
    truth = pl.DataFrame({"rid": np.arange(tr.height), "station_id": tr["station_id"].cast(pl.Utf8),
                          "t_ns": t_tr, "variable": tr["variable"].cast(pl.Utf8),
                          "value": tr["value"].cast(pl.Float64), "gap_id": tr["gap_id"].cast(pl.Int64),
                          "cls": tr["cls"].cast(pl.Utf8), "dur_h": tr["dur_h"].cast(pl.Int64)})
    stations = sorted(set(truth["station_id"].to_list()))
    variables = sorted(set(truth["variable"].to_list()))
    print(f"truth: {truth.height:,} slots, {truth['gap_id'].n_unique()} gaps, variables {variables}")

    fp = gd / "sandbox_gapfilled.parquet"
    cols = schema_names(fp)
    valcol = "value_filled" if "value_filled" in cols else "value"
    fl = scan_window(fp, ["station_id", "time", "variable", valcol],
                     pl.col("station_id").cast(pl.Utf8).is_in(stations)
                     & pl.col("variable").cast(pl.Utf8).is_in(variables),
                     int(t_tr.min()), int(t_tr.max()) + NS_H)
    t_fl, _ = to_ns(fl["time"], fp.name)
    fl = pl.DataFrame({"station_id": fl["station_id"].cast(pl.Utf8), "t_ns": t_fl,
                       "variable": fl["variable"].cast(pl.Utf8),
                       "fill": fl[valcol].cast(pl.Float64)}).unique(
        subset=["station_id", "t_ns", "variable"], keep="last")
    truth = truth.join(fl, on=["station_id", "t_ns", "variable"], how="left").sort("rid")
    fill = truth["fill"].to_numpy()
    print(f"filler column '{valcol}': {np.isfinite(fill).sum():,} of {truth.height:,} slots filled")

    v_idx = {v: i for i, v in enumerate(variables)}

    # ---- dense hourly cube from the corrected cache, truth slots masked out
    t_min, t_max = int(t_tr.min()), int(t_tr.max())
    T0 = (t_min // NS_H) * NS_H - 10 * NS_DAY
    H = int((t_max - T0) // NS_H) + 2
    c = scan_window(cache, ["station_id", "time", "variable", "value", "is_valid"],
                    pl.col("is_valid") & pl.col("variable").cast(pl.Utf8).is_in(variables),
                    T0, T0 + H * NS_H)
    t_c, _ = to_ns(c["time"], cache.name)
    keep = (t_c >= T0) & (t_c < T0 + H * NS_H)
    c_st = c["station_id"].cast(pl.Utf8).to_numpy()[keep]
    c_var = c["variable"].cast(pl.Utf8).to_numpy()[keep]
    c_val = c["value"].cast(pl.Float64).to_numpy()[keep]
    t_c = t_c[keep]
    aligned = (t_c - T0) % NS_H == 0
    if aligned.mean() < 0.99:
        die(f"cache times are not on the hour ({100 * aligned.mean():.1f}% aligned)")
    cache_stations = sorted(set(c_st.tolist()) | set(stations))
    s_idx = {s: i for i, s in enumerate(cache_stations)}
    ok = aligned & np.isfinite(c_val)
    V = np.full((H, len(variables), len(cache_stations)), np.nan)
    V[(t_c[ok] - T0) // NS_H, np.array([v_idx[x] for x in c_var[ok]]),
      np.array([s_idx[x] for x in c_st[ok]])] = c_val[ok]
    del c
    print(f"dense cube: {H} hours x {len(variables)} variables x {len(cache_stations)} stations")

    h = (truth["t_ns"].to_numpy() - T0) // NS_H
    vi = np.array([v_idx[x] for x in truth["variable"].to_list()])
    si = np.array([s_idx[x] for x in truth["station_id"].to_list()])
    val = truth["value"].to_numpy()
    same = np.isclose(V[h, vi, si], val, rtol=1e-5, atol=1e-6)
    if same.mean() < 0.999:
        die(f"only {100 * same.mean():.2f}% of truth values sit at their cache slots; "
            "wrong cache or misaligned times")
    print(f"GATE: {100 * same.mean():.3f}% of truth values found at their cache slots")
    V[h, vi, si] = np.nan  # the filler never saw these

    nb = neighbors(args.sites_csv, cache_stations, args.k)

    # ---- gap starts (plan.csv if present, else the first truth slot of each gap)
    gid = truth["gap_id"].to_numpy()
    t0_of = {}
    plan = gd / "plan.csv"
    if plan.exists():
        pdf = pd.read_csv(plan)
        if {"gap_id", "t0"} <= set(pdf.columns):
            tt = pd.to_datetime(pdf["t0"], utc=True)
            t0_of = {int(g): int(x.value) for g, x in zip(pdf["gap_id"], tt)}
            print(f"gap starts from {plan}")
    first = pd.Series(truth["t_ns"].to_numpy()).groupby(gid).min()
    for g, x in first.items():
        t0_of.setdefault(int(g), int(x))
    g_t0 = np.array([t0_of[int(g)] for g in gid])
    h0 = (g_t0 - T0) // NS_H
    year = g_t0.astype("datetime64[ns]").astype("datetime64[Y]").astype(np.int64) + 1970

    # ---- baselines
    base = {}
    base["nbr"] = gather_nbr(V, h, vi, si, nb)
    persist = np.full(len(h), np.nan)
    offset = np.full(len(h), np.nan)
    key = pd.DataFrame({"g": gid, "v": vi, "s": si, "h0": h0})
    for (g, v, s, hz), rows in key.groupby(["g", "v", "s", "h0"]).indices.items():
        back = V[max(0, hz - PERSIST_MAX_H):hz, v, s]
        f = np.flatnonzero(np.isfinite(back))
        if f.size:
            persist[rows] = back[f[-1]]
        ctx = np.arange(max(0, hz - CTX_H), hz)
        own = V[ctx, v, s]
        nbm = gather_nbr(V, ctx, np.full(ctx.size, v), np.full(ctx.size, s), nb)
        d = own - nbm
        d = d[np.isfinite(d)]
        if d.size >= 12:
            offset[rows] = d.mean()
    base["persist"] = persist
    base["nbr_offset"] = base["nbr"] + offset
    diurnal = np.full(len(h), np.nan)
    k = (h - h0) // 24 + 1
    for extra in range(4):
        hh = h - 24 * (k + extra)
        cand = np.where(hh >= 0, V[np.maximum(hh, 0), vi, si], np.nan)
        diurnal = np.where(np.isnan(diurnal), cand, diurnal)
    base["diurnal"] = diurnal

    # ---- the companion analysis at the same station-hours
    for m in ("stack", "lgbm", "hrrr"):
        base[m] = np.full(len(h), np.nan)
    units = {}
    print("\ncompanion analysis (Paper A LOO parquets):")
    for pa, cv in CACHE_OF.items():
        if cv not in v_idx:
            continue
        files = [Path(args.reports) / f"preds_{pa}_{y}-01-01_{y + 1}-01-01_{tg}.parquet"
                 for y in (2024, 2025) for tg in ("lgbm", "hrrr")]
        if not all(f.exists() for f in files):
            print(f"  {pa} ({cv}): LOO parquets incomplete, skipped")
            continue
        A = companion_analysis(args.reports, pa)
        rows = truth.filter(pl.col("variable") == cv).select(["rid", "station_id", "t_ns", "value"])
        best = None
        for lag in (0, -1, 1):
            j = rows.join(A.with_columns((pl.col("t_ns") - lag * NS_H).alias("t_ns")),
                          on=["station_id", "t_ns"], how="inner")
            if j.height == 0:
                continue
            yv, yt = j["value"].to_numpy(), j["y_true"].to_numpy()
            for a_, b_, lab in UNIT_CANDS:
                r = np.abs(yv - (a_ * yt + b_))
                med = float(np.median(r))
                if best is None or med < best[0]:
                    best = (med, lag, a_, b_, lab, j, float(np.mean(r <= 1e-3 + 1e-3 * np.abs(yv))))
        if best is None:
            msg = f"{pa}: no station-hour of the LOO parquets matches a truth slot"
            if pa in EXPECT_STACK_RMSE:
                die(msg)
            print(f"  [skip] {msg}")
            continue
        med, lag, a_, b_, lab, j, frac = best
        spread = float(np.subtract(*np.percentile(j["value"].to_numpy(), [95, 5])))
        if med > max(1e-6, 0.002 * spread) or frac < 0.9:
            msg = (f"{pa}: LOO y_true does not match the cache truth (best: {lab}, lag {lag} h, "
                   f"median |diff| {med:.4g}, {100 * frac:.1f}% within tolerance)")
            if pa in EXPECT_STACK_RMSE:
                die(msg)
            print(f"  [skip] {msg}")
            continue
        if lag != 0:
            print(f"  WARNING {pa}: y_true matches the cache best at a {lag:+d} h shift; used that alignment")
        units[cv] = lab
        ridx = j["rid"].to_numpy()
        for m in ("stack", "lgbm", "hrrr"):
            base[m][ridx] = a_ * j[f"pred_{m}"].to_numpy() + b_
        print(f"  {pa} -> {cv}: {j.height:,} of {rows.height:,} truth slots matched, units: {lab}, "
              f"{100 * frac:.1f}% of y_true equal the cache truth")

    # ---- per-variable table (items 2 and 3)
    df = pd.DataFrame({"cls": truth["cls"].to_numpy(), "dur_h": truth["dur_h"].to_numpy(),
                       "variable": truth["variable"].to_numpy(), "gap_id": gid, "year": year,
                       "value": val, "fill": fill, **{m: base[m] for m in BASELINES}})
    out = []
    for (cl, du, va), g in df.groupby(["cls", "dur_h", "variable"], sort=True):
        fm = np.isfinite(g["fill"].to_numpy())
        ef = (g["fill"] - g["value"]).to_numpy()
        sf = scores(ef[fm])
        row = {"cls": cl, "dur_h": int(du), "variable": va, "n_slots": len(g),
               "n_gaps": g["gap_id"].nunique(), "n_filled": sf["n"], "bf_fill": sf["bf"],
               "rmse_fill": sf["rmse"], "mae_fill": sf["mae"], "bias_fill": sf["bias"]}
        for m in BASELINES:
            mm = fm & np.isfinite(g[m].to_numpy())
            em = (g[m] - g["value"]).to_numpy()[mm]
            s_ = scores(em)
            row[f"n_{m}"] = s_["n"]
            row[f"bf_{m}"] = s_["bf"]
            row[f"rmse_{m}"] = s_["rmse"]
            row[f"mae_{m}"] = s_["mae"]
            row[f"bias_{m}"] = s_["bias"]
            row[f"ratio_{m}"] = scores(ef[mm])["bf"] / s_["bf"] if s_["n"] else np.nan
        out.append(row)
    pv = pd.DataFrame(out)

    t4 = gd / "table4_metrics.csv"
    if t4.exists():
        old = pd.read_csv(t4)
        mm = pv.merge(old, on=["cls", "dur_h", "variable"], how="inner", suffixes=("", "_t4"))
        if mm.empty or "rmse_bias_free" not in mm.columns:
            die(f"cannot match {t4} rows on cls, dur_h, variable")
        dif = np.abs(mm["bf_fill"] - mm["rmse_bias_free"]) / np.maximum(mm["rmse_bias_free"].abs(), 1e-9)
        if (dif > 1e-3).any():
            print(mm.loc[dif > 1e-3, ["cls", "dur_h", "variable", "bf_fill", "rmse_bias_free"]].to_string())
            die("filler bias-free RMSE does not reproduce table4_metrics.csv")
        print(f"\nGATE: filler bias-free RMSE reproduces {t4} in all {len(mm)} cells")
        if "n_values" in mm.columns:
            nmis = mm[(mm["n_values"] != mm["n_filled"]) & (mm["n_values"] != mm["n_slots"])]
            if len(nmis):
                print(f"[note] n_values differs in {len(nmis)} cells (csv vs filled/slots), e.g.\n"
                      + nmis[["cls", "dur_h", "variable", "n_values", "n_filled", "n_slots"]].head(6).to_string())
        for b_ in ("persistence", "nbr_mean"):
            col = f"rmse_{b_}"
            if col in mm.columns and mm[col].notna().any():
                mine = "rmse_persist" if b_ == "persistence" else "rmse_nbr"
                z = mm[mm[col].notna()]
                print(f"[info] type C {b_} raw RMSE, archived vs this run (median abs diff "
                      f"{np.median(np.abs(z[col] - z[mine])):.4f}; this run masks concurrent synthetic gaps)")
    else:
        print(f"[warn] {t4} not found; filler gate skipped")

    write_csv(pv, OUT / "table4_per_variable.csv")

    # ---- normalized Table 4: unitless ratios, medians across variables
    norm = []
    for (cl, du), g in pv.groupby(["cls", "dur_h"], sort=True):
        r = {"cls": cl, "dur_h": int(du), "n_values": int(g["n_filled"].sum()), "n_vars": len(g),
             "median_bf_fill_native": float(g["bf_fill"].median())}
        for m in ("persist", "diurnal", "nbr", "nbr_offset", "stack"):
            x = g[f"ratio_{m}"].dropna()
            r[f"med_ratio_{m}"] = float(x.median()) if len(x) else np.nan
            r[f"nvars_{m}"] = len(x)
            r[f"nvars_fill_better_{m}"] = int((x < 1).sum())
        norm.append(r)
    nt = pd.DataFrame(norm)
    print("\n== normalized Table 4: filler bias-free RMSE / baseline bias-free RMSE, median "
          "across variables (below 1 means the filler wins) ==")
    print(f"{'class':<6}{'dur':>5}{'values':>8}  {'persist':>12}{'diurnal':>12}{'nbr mean':>12}"
          f"{'nbr+offset':>12}{'analysis':>12}")
    for _, r in nt.iterrows():
        cells = "".join(f"{(format(r[f'med_ratio_{m}'], '.2f') + ' (' + str(r[f'nvars_fill_better_{m}']) + '/' + str(r[f'nvars_{m}']) + ')') if r[f'nvars_{m}'] else '-':>12}"
                        for m in ("persist", "diurnal", "nbr", "nbr_offset", "stack"))
        print(f"{r['cls']:<6}{r['dur_h']:>5d}{r['n_values']:>8d}  {cells}")
    print("(k/n) = variables where the filler beats that baseline / variables scored.")
    write_csv(nt, OUT / "table4_normalized.csv")

    # ---- item 2: filler against the companion analysis, with gap-bootstrap CIs
    rng = np.random.default_rng(args.seed)
    rows2 = []
    have = sorted(units)
    for va in have:
        dv = df[(df["variable"] == va) & np.isfinite(df["fill"]) & np.isfinite(df["stack"])]
        groups = [(cl, du, g) for (cl, du), g in dv.groupby(["cls", "dur_h"])] + \
                 [(cl, "all", g) for cl, g in dv.groupby("cls")]
        for cl, du, g in groups:
            for yr in ("2024", "2025", "all"):
                gg = g if yr == "all" else g[g["year"] == int(yr)]
                if len(gg) == 0:
                    continue
                ef = (gg["fill"] - gg["value"]).to_numpy()
                es = (gg["stack"] - gg["value"]).to_numpy()
                sf, ss = scores(ef), scores(es)
                lo, hi, G = gap_boot_ratio(gg["gap_id"].to_numpy(), ef, es, rng, args.n_boot)
                rows2.append({"variable": va, "units": units[va], "cls": cl, "dur_h": du, "year": yr,
                              "n_values": sf["n"], "n_gaps": G, "bf_fill": sf["bf"], "bf_stack": ss["bf"],
                              "bf_lgbm": scores((gg["lgbm"] - gg["value"]).to_numpy())["bf"],
                              "bf_hrrr": scores((gg["hrrr"] - gg["value"]).to_numpy())["bf"],
                              "rmse_fill": sf["rmse"], "rmse_stack": ss["rmse"],
                              "bias_fill": sf["bias"], "bias_stack": ss["bias"],
                              "ratio_fill_to_stack": sf["bf"] / ss["bf"], "ratio_lo": lo, "ratio_hi": hi})
    if rows2:
        ga = pd.DataFrame(rows2)
        print("\n== gap filler vs companion analysis on the same synthetic-outage station-hours ==")
        print("ratio = filler bias-free RMSE / analysis bias-free RMSE; 95% CI resamples whole gaps")
        for va in have:
            print(f"\n  {va} (cache units; analysis mapped by: {units[va]})")
            print(f"  {'class':<6}{'dur':>5}{'year':>6}{'values':>8}{'gaps':>6}{'filler':>9}"
                  f"{'analysis':>10}{'ratio':>8}{'95% CI':>16}")
            for _, r in ga[ga["variable"] == va].iterrows():
                if r["year"] == "2024":
                    continue
                print(f"  {r['cls']:<6}{str(r['dur_h']):>5}{r['year']:>6}{r['n_values']:>8d}{r['n_gaps']:>6d}"
                      f"{r['bf_fill']:>9.3f}{r['bf_stack']:>10.3f}{r['ratio_fill_to_stack']:>8.2f}"
                      f"{'[' + format(r['ratio_lo'], '.2f') + ', ' + format(r['ratio_hi'], '.2f') + ']':>16}")
        print("\n  Lead with 2025: the base models and the 2025 stack were fit on 2024, so 2025 is "
              "out of sample in time. The 2024 rows are in the CSV only; if a base model was "
              "trained on 2024, its 2024 predictions are in-sample in time and may flatter the analysis.")
        write_csv(ga, OUT / "gap_filler_vs_analysis.csv")
    else:
        print("\n[warn] no variable had complete LOO parquets; item 2 comparison not produced")


# =================================================================== main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("width90")
    s.add_argument("--recenter-dir", default="results_partb/recenter_v3")
    s.add_argument("--vars", nargs="+", default=["station_pressure", "air_temperature"])

    s = sub.add_parser("table5")
    s.add_argument("--reports", default="outputs/reports")
    s.add_argument("--table5", default="results_partb/solar_ab/table5.csv")
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--block-days", type=int, default=3)
    s.add_argument("--seed", type=int, default=20261130)

    s = sub.add_parser("feed")
    s.add_argument("--goes-raw", default="data/raw/goes")
    s.add_argument("--products", nargs="+", default=["CODC", "ACMC", "LSTC", "DSRC"])

    s = sub.add_parser("cod2024")
    s.add_argument("--zarr", default="data/cache/covariate_goes.zarr")
    s.add_argument("--seed", type=int, default=20261130)
    s.add_argument("--no-gate", action="store_true",
                   help="compare 2024 with 2025 even if the 2025 seam numbers do not reproduce")

    s = sub.add_parser("ckpt")
    s.add_argument("--ckpt-base", default="checkpoints/unet_solar_radiation_goesbase.pt")
    s.add_argument("--ckpt-goes", default="checkpoints/unet_solar_radiation_goes.pt")

    s = sub.add_parser("gaps")
    s.add_argument("--cache", default="data/cache/stations.parquet")
    s.add_argument("--gapdir", default="results_partb/gapfill_verif")
    s.add_argument("--sites-csv", default="KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv")
    s.add_argument("--reports", default="outputs/reports")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=20261130)

    args = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    print(f"cwd: {os.getcwd()}  script md5: {md5(__file__)}")
    print(f"numpy {np.__version__}  pandas {pd.__version__}  polars {pl.__version__}")
    OUT.mkdir(parents=True, exist_ok=True)
    {"width90": cmd_width90, "table5": cmd_table5, "feed": cmd_feed, "cod2024": cmd_cod2024,
     "ckpt": cmd_ckpt, "gaps": cmd_gaps}[args.cmd](args)


if __name__ == "__main__":
    main()
