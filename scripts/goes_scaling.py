#!/usr/bin/env python3
"""goes_scaling.py - Part B: put back the GOES input scaling the satellite arm was trained with.
Run from the repo root.

  rebuild   rebuild the training-time scaling (a mean and a standard deviation for each of the two GOES
            fields) and write the sidecar checkpoints/unet_solar_radiation_goes.input_scaling.json
  gate      compare a short re-evaluation with the August runs, station-hour by station-hour
  compare   the full-year satellite dumps (bug run, rule MN as first scored, rule MN with the training
            scaling) against the baseline arm, by era, season and month

Why. TileDataset (src/data/tile_dataset.py) standardizes swdn_proxy and log1p(cod) with a mean and standard
deviation that it computes each time it is built, from 48 evenly spaced hours of covariate_goes.zarr as the
cube is at that moment; 18 of the 48 fall after the 4 April 2025 handoff. The checkpoint does not store them.
Training (7 Aug 2026) took them from the v1 cube, whose CODC filter (DQF <= 1) had dropped every daytime GOES-19
COD; each later fix of the GOES-19 hours changed them, so the rule MN and rule B evaluations scaled every
satellite input, GOES-16 hours included, differently from training.

How rebuild recovers the training values. The v1 cube is gone, but only its 48 sample hours matter:
  cod         GOES-16 hours are unchanged since August (the fixes rewrote only hours from 2025-04-04T15).
              GOES-19 hours are re-read from the raw CODC file with ingest_goes.py (v1)'s own filter and
              sampler (DQF <= 1, bilinear onto the cached map); an hour with no readable file was never
              written by either ingest and keeps the cube's fill value.
  swdn_proxy  GOES-16 hours are unchanged. GOES-19 daytime hours are rebuilt from that v1 COD with
              build_solar_proxy.py's formula and the cube's cloud mask (ACMC was never re-ingested).
Self-checks, all before anything is written: the v1 re-read of each GOES-16 sample hour equals the cube; the
v2 rule MN re-read of each GOES-19 sample hour equals the cube; the proxy formula applied to today's COD gives
today's proxy at every daytime sample hour. The two numbers per field then come from TileDataset's own code,
run on two small stores holding only the 48 sample hours: one with today's values (must equal the live cube's
numbers exactly) and one with the rebuilt v1 values (the training scaling).

What the gate then proves: the rebuilt scaling reproduces the August evaluation (8 Aug, 02:45 Central), which
ran on the same v1 cube as training (7 Aug, 15:12 Central) unless the cube changed in those eleven hours.
"""
import argparse
import datetime as dt
import glob
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ZARR = ROOT / "data/cache/covariate_goes.zarr"
MAP_DIR = ROOT / "data/cache/goes_maps"
RAW = ROOT / "data/raw/goes"
CKPT = Path("checkpoints/unet_solar_radiation_goes.pt")
OUT = Path("results_partb/goes_scaling")
TMP = Path("outputs/tmp_goes_scaling")
SEAM = pd.Timestamp("2025-04-04T15:00", tz="UTC")
TRAIN_START = dt.datetime(2026, 8, 7, 20, 12, tzinfo=dt.timezone.utc)   # train_B_goes.log, 15:12 Central
STEM = "preds_solar_radiation_2025-01-01_2026-01-01"
C_TAU, ALPHA_BAR = 7.7, 0.5          # build_solar_proxy.py defaults; checked by the proxy self-check
PINS = {"scripts/ingest_goes.py": "4ef18d79d2d1d58a2cbf87b53f385db0",        # v1, built the August cube
        "scripts/ingest_goes_v2.py": "21e4a85414f3801e3564edc679431451",
        "scripts/build_solar_proxy.py": "9906b7f40b99a515525c62916cee582a",
        "src/data/tile_dataset.py": "2675870b409b742f2533e4e2b7e4dd52"}


def die(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def same(a, b):
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


# ------------------------------------------------------------------ rebuild

def tile_scaling(store):
    """The GOES scaling TileDataset computes for a cube, by its own code (heavy station loading skipped)."""
    from src.data.tile_dataset import TileDataset, TileDatasetConfig
    heavy = TileDataset._load_heavy
    TileDataset._load_heavy = lambda self: None
    try:
        ds = TileDataset(TileDatasetConfig(variable="solar_radiation", use_goes=True), None, "unused", "unused",
                         times=np.array([], dtype="datetime64[ns]"), goes_zarr=store)
    finally:
        TileDataset._load_heavy = heavy
    return {f: (float(m), float(s)) for f, (m, s) in ds._goes_norm.items()}


def new_array(g, name, shape, chunks, dtype, fill):
    """Create an array in a zarr group under zarr 2 (create_dataset) or zarr 3 (create_array)."""
    import zarr
    if int(zarr.__version__.split(".")[0]) >= 3:
        return g.create_array(name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill)
    return g.create_dataset(name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill)


def sample_store(path, root, idx, fields):
    """A zarr store with the live time axis and only the sample hours filled."""
    import zarr
    if path.exists():
        shutil.rmtree(path)
    g = zarr.open_group(str(path), mode="w")
    tv = np.asarray(root["time"][:])
    t = new_array(g, "time", tv.shape, tv.shape, tv.dtype, 0)
    t[:] = tv
    t.attrs.update(dict(root["time"].attrs))
    if not np.array_equal(np.asarray(t[:]), tv):
        die(f"time axis not copied exactly into {path}")
    n = tv.shape[0]
    for name, rows in fields.items():
        ny, nx = rows[0].shape
        a = new_array(g, name, (n, ny, nx), (1, ny, nx), "f4", np.nan)
        for ti, r in zip(idx, rows):
            a[int(ti)] = r
    return str(path)


def cmd_rebuild(a):
    import zarr
    print(f"ARGV: {' '.join(sys.argv)}")
    for rel, want in PINS.items():
        got = md5(ROOT / rel) if (ROOT / rel).exists() else "missing"
        if got != want:
            die(f"{rel} md5 {got}, expected {want}")
        print(f"md5 ok  {rel}")
    if not CKPT.exists():
        die(f"missing {CKPT}")
    v1 = load_module("ingest_v1", "scripts/ingest_goes.py")
    v2 = load_module("ingest_v2", "scripts/ingest_goes_v2.py")
    bsp = load_module("proxy_builder", "scripts/build_solar_proxy.py")
    from src.utils.grid import GridSpec
    from src.features.feature_engineering import solar_geometry, clearsky_ghi

    root = zarr.open(str(ZARR), mode="r")
    print(f"zarr {zarr.__version__}, numpy {np.__version__}")
    for rel in ("src/data/tile_dataset.py", str(CKPT)):
        mt = dt.datetime.fromtimestamp((ROOT / rel).stat().st_mtime, dt.timezone.utc)
        flag = "  (after training began: the August code or file may differ; the gate will tell)" if mt > TRAIN_START else ""
        print(f"last modified {mt:%Y-%m-%d %H:%MZ}  {rel}{flag}")
    times = bsp.decode_time(root["time"])
    n = len(times)
    idx = np.linspace(0, n - 1, min(n, 48)).astype(int)          # TileDataset's own sample rule
    print(f"cube: {n} hours ({times[0]:%Y-%m-%d %H}Z to {times[-1]:%Y-%m-%d %H}Z); "
          f"TileDataset scales GOES inputs from {len(idx)} of them")
    print(f"proxy formula recorded in the cube: {dict(root.attrs).get('proxy_formula')}")
    grid = GridSpec()
    ny, nx = grid.shape
    lon2d, lat2d = grid.lonlat_fields()
    elev = bsp.load_static_elevation((ny, nx))
    maps = {}
    for f in sorted(MAP_DIR.glob("map_*.npz")):
        z = np.load(f, allow_pickle=False)
        maps[f.stem.split("_")[1]] = {"row": z["row"], "col": z["col"], "inside": z["inside"]}
    if not maps:
        die(f"no sampling maps in {MAP_DIR}")

    def codc_file(t):
        doy = t.timetuple().tm_yday
        hits = sorted(glob.glob(str(RAW / "CODC" / f"{t.year}" / f"{doy:03d}"
                                    / f"*_s{t.year}{doy:03d}{t.hour:02d}*.nc")))
        return hits[0] if hits else None

    def reread(mod, path, rule=None):
        """One CODC file through an ingest module's own filter and sampler; None if the ingest could not read it."""
        try:
            ds = mod.open_ds(path)
            key, _ = mod.proj_key(ds)
        except Exception as e:
            print(f"  unreadable, as the ingests treat it (never written): {Path(path).name} ({e})")
            return None
        if key not in maps:
            die(f"no cached map for {Path(path).name} (projection {key})")
        mp = maps[key]
        cands, mode, max_dqf = mod.PRODUCTS["CODC"]
        var = next((v for v in cands if v in ds), None)
        if var is None:
            die(f"{path}: no COD variable")
        try:
            arr = ds[var].values.astype(np.float32)
            if "DQF" in ds:
                keep = (ds["DQF"].values <= max_dqf) if rule is None else mod.dqf_keep(ds, "CODC", max_dqf,
                                                                                    mod.RULES[rule])
                arr = np.where(keep, arr, np.nan)
        except Exception as e:
            print(f"  unreadable, as the ingests treat it (never written): {Path(path).name} ({e})")
            ds.close()
            return None
        out = mod.bilinear(arr, mp["row"], mp["col"], mp["inside"])
        ds.close()
        return out

    def proxy(t, ti, cod):
        """build_solar_proxy.py cmd_build, one hour."""
        cos_sza = solar_geometry(t, lat2d, lon2d)["cos_sza"]
        if float(cos_sza.max()) <= 0.0:
            return np.zeros((ny, nx), dtype=np.float32), False
        ghi0 = clearsky_ghi(cos_sza, elev)
        msk = np.asarray(root["cloud_mask"][ti])
        mvalid = np.asarray(root["cloud_mask_valid"][ti]) > 0
        tc = bsp.t_cloud_from(cod, msk, C_TAU, ALPHA_BAR)
        p = (ghi0 * tc).astype(np.float32)
        p[~mvalid & (cos_sza > 0.0)] = np.nan
        return p, True

    print("\n== the 48 sample hours: self-checks and the v1 rebuild ==")
    print(f"{'k':>3} {'hour (UTC)':16} sat {'sun':5} {'file':5} {'COD re-read = cube':20} "
          f"{'proxy(today COD) = cube':24} {'COD finite % today / v1':>25}")
    live = {"cod": [], "swdn_proxy": []}
    old = {"cod": [], "swdn_proxy": []}
    fails, rebuilt, late = [], [], []
    for k, ti in enumerate(idx):
        t = times[ti]
        sat = "G16" if t < SEAM else "G19"
        cod_now = np.asarray(root["cod"][ti])
        px_now = np.asarray(root["swdn_proxy"][ti])
        live["cod"].append(cod_now)
        live["swdn_proxy"].append(px_now)
        f = codc_file(t)
        chk = "no file"
        if f is not None:
            r = reread(v1, f) if sat == "G16" else reread(v2, f, "MN")
            if r is None:                      # neither ingest wrote this hour: the cube must hold its fill
                f, ok = None, not np.isfinite(cod_now).any()
                chk = f"unreadable: {'yes' if ok else 'NO'}"
            else:
                ok = same(r, cod_now)
                chk = f"{'v1' if sat == 'G16' else 'v2 MN'}: {'yes' if ok else 'NO'}"
            if not ok:
                fails.append(f"{t:%Y-%m-%dT%H} {sat}: COD re-read differs from the cube")
        cod_old = cod_now
        if sat == "G19" and f is not None:
            cod_old = reread(v1, f)
            if cod_old is None:
                fails.append(f"{t:%Y-%m-%dT%H} {sat}: readable for v2 but not for v1")
                cod_old = cod_now
            rebuilt.append(f"{t:%Y-%m-%dT%H}")
            mt = dt.datetime.fromtimestamp(Path(f).stat().st_mtime, dt.timezone.utc)
            if mt > TRAIN_START:
                late.append(f"{t:%Y-%m-%dT%H} ({Path(f).name}, modified {mt:%Y-%m-%d %H:%MZ})")
        p_now, day = proxy(t, ti, cod_now)
        pk = same(p_now, px_now)
        if not pk:
            fails.append(f"{t:%Y-%m-%dT%H} {sat}: proxy formula on today's COD differs from the cube's proxy")
        px_old = px_now
        if sat == "G19" and day and f is not None:
            px_old, _ = proxy(t, ti, cod_old)
        old["cod"].append(cod_old)
        old["swdn_proxy"].append(px_old)
        fin_now = 100 * np.isfinite(cod_now).mean()
        fin_old = 100 * np.isfinite(cod_old).mean()
        print(f"{k:3d} {t:%Y-%m-%d %H}Z   {sat} {'day' if day else 'night':5} {'yes' if f else 'no':5} "
              f"{chk:20} {'yes' if pk else 'NO':24} {fin_now:12.1f} / {fin_old:5.1f}")
    if fails:
        print("\nself-check failures:")
        for x in fails:
            print(f"  {x}")
        die("the rebuild cannot be trusted; nothing written")
    print(f"\nGATE: every self-check passed; {len(rebuilt)} GOES-19 sample hours rebuilt with the v1 filter")
    if late:
        print("note: these raw files are dated after training began; if any arrived after August, the v1 cube "
              "never held them and the gate will fail:")
        for x in late:
            print(f"  {x}")

    TMP.mkdir(parents=True, exist_ok=True)
    s_cube = tile_scaling(str(ZARR))
    s_live = tile_scaling(sample_store(TMP / "today.zarr", root, idx, live))
    s_old = tile_scaling(sample_store(TMP / "v1.zarr", root, idx, old))
    if s_live != s_cube:
        die(f"the 48-hour store does not reproduce the live cube's scaling: {s_live} vs {s_cube}")
    print("GATE: TileDataset on the 48-hour store of today's values reproduces the live cube's scaling exactly")
    if not a.keep_tmp:
        shutil.rmtree(TMP)

    print("\n== GOES input scaling (TileDataset mean and sd; cod is log1p(COD)) ==")
    print(f"{'field':12}{'training mean':>15}{'sd':>12}{'today mean':>14}{'sd':>12}")
    for fld in s_old:
        print(f"{fld:12}{s_old[fld][0]:15.4f}{s_old[fld][1]:12.4f}{s_cube[fld][0]:14.4f}{s_cube[fld][1]:12.4f}")
    print("\nwhat the network receives for a few raw inputs (z = (x - mean) / sd):")
    print(f"{'input':28}{'training scaling':>18}{'today scaling':>15}")
    for fld, lab, x in (("cod", "COD 0 (GOES-19 clear)", 0.0), ("cod", "COD 5", np.log1p(5.0)),
                        ("cod", "COD 30", np.log1p(30.0)), ("swdn_proxy", "proxy 0 W m-2 (night)", 0.0),
                        ("swdn_proxy", "proxy 400 W m-2", 400.0), ("swdn_proxy", "proxy 800 W m-2", 800.0)):
        zo = (x - s_old[fld][0]) / s_old[fld][1]
        zn = (x - s_cube[fld][0]) / s_cube[fld][1]
        print(f"{lab:28}{zo:18.3f}{zn:15.3f}")
    print("missing pixels enter as z = 0, the field mean, under either scaling")

    side = CKPT.with_name(CKPT.stem + ".input_scaling.json")
    meta = {"what": "GOES input scaling the satellite arm was trained with (TileDataset _goes_norm), "
                    "rebuilt by scripts/goes_scaling.py rebuild",
            "checkpoint": str(CKPT), "checkpoint_md5": md5(CKPT),
            "goes_norm": {f: list(v) for f, v in s_old.items()},
            "today_cube_goes_norm": {f: list(v) for f, v in s_cube.items()},
            "sample_hours": [f"{times[i]:%Y-%m-%dT%H}" for i in idx],
            "goes19_hours_rebuilt_with_v1": rebuilt,
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if side.exists():
        prev = json.loads(side.read_text())
        if prev.get("goes_norm") != meta["goes_norm"] or prev.get("checkpoint_md5") != meta["checkpoint_md5"]:
            die(f"{side} exists with other values; move it aside to rebuild")
        print(f"\n{side} already holds these values; left as is")
    else:
        side.write_text(json.dumps(meta, indent=1) + "\n")
        print(f"\nwrote {side} (md5 {md5(side)})")


# ------------------------------------------------------------------ gate

def load(path, tag):
    import partb_open_items as P
    if not path.exists():
        die(f"missing {path}")
    d = P.load_solar(path)
    return d.rename({"y_pred": tag, "y_true": f"y_{tag}"})


def cmd_gate(a):
    print(f"ARGV: {' '.join(sys.argv)}")
    rep = Path("outputs/reports")
    S, E = a.start, a.end
    lo, hi = int(pd.Timestamp(S, tz="UTC").value), int(pd.Timestamp(E, tz="UTC").value)
    src = {"base now": rep / f"preds_solar_radiation_{S}_{E}_{a.base_tag}.parquet",
           "base Aug": rep / f"{STEM}_goesbase.parquet",
           "sat now": rep / f"preds_solar_radiation_{S}_{E}_{a.sat_tag}.parquet",
           "sat bug": rep / f"{STEM}_goes_dqfbug.parquet",
           "sat MN": Path(a.mn)}
    d = None
    for k, p in src.items():
        x = load(p, k).filter((pl.col("t_ns") >= lo) & (pl.col("t_ns") < hi))
        d = x if d is None else d.join(x, on=["station_id", "t_ns"], how="inner")
    ys = [f"y_{k}" for k in src]
    yv = d.select(ys).to_numpy()
    if np.nanmax(np.abs(yv - yv[:, :1])) > 1e-6:
        die("observed values differ between the dumps on shared station-hours")
    d = d.filter(pl.all_horizontal(pl.col(list(src) + ys[:1]).is_finite()))
    day = d[ys[0]].to_numpy() > 1
    print(f"station-hours in all five dumps, {S} to {E}: {d.height:,} ({day.sum():,} daytime)")
    if d.height < 500 or day.sum() < 50:
        die("too few shared station-hours to judge")
    st = {}
    print(f"{'pair':28}{'identical':>11}{'mean diff':>11}{'mean |diff| day':>17}{'p99 |diff|':>12}{'max':>9}")
    for a_, b_ in (("base Aug", "base now"), ("sat bug", "sat now"), ("sat MN", "sat now"), ("sat bug", "sat MN")):
        x = (d[b_] - d[a_]).to_numpy()
        st[(a_, b_)] = r = dict(same=float(np.mean(np.abs(x) < 1e-6)), mean=float(x.mean()),
                                day=float(np.abs(x[day]).mean()), p99=float(np.percentile(np.abs(x), 99)),
                                mx=float(np.abs(x).max()))
        print(f"{b_ + ' - ' + a_:28}{100 * r['same']:10.2f}%{r['mean']:+11.3f}{r['day']:17.3f}"
              f"{r['p99']:12.3f}{r['mx']:9.2f}")
    env, sat, ref = st[("base Aug", "base now")], st[("sat bug", "sat now")], st[("sat bug", "sat MN")]
    if sat["same"] > 0.9999:
        verdict, ok = ("EXACT: with the rebuilt scaling, today's satellite arm reproduces the August evaluation "
                       "on these GOES-16 hours, station-hour for station-hour, so the rebuilt scaling is the one "
                       "that evaluation used (computed from the v1 cube the model was trained on the day before)."), True
    elif env["same"] <= 0.9999 and sat["day"] <= max(3 * env["day"], 1e-3) and sat["day"] <= 0.1 * ref["day"]:
        verdict, ok = (f"NEAR: the satellite arm differs from August by mean |diff| {sat['day']:.3f} W m-2 by day, "
                       f"no more than the baseline arm (no GOES input) drifted since August ({env['day']:.3f}), and "
                       f"under a tenth of what the rescaling did ({ref['day']:.3f}). The scaling is the training one; "
                       "the small residue is a software or driver change since August, seen in both arms."), True
    else:
        verdict, ok = (f"FAIL: the satellite arm still differs from August by mean |diff| {sat['day']:.3f} W m-2 by "
                       f"day (baseline arm drift {env['day']:.3f}; rescaling effect {ref['day']:.3f}). The rebuilt "
                       "scaling is not the training one."), False
    print(f"\nVERDICT: {verdict}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.json").write_text(json.dumps({"verdict": verdict.split(":")[0], "window": [S, E],
                                               "pairs": {f"{b} - {a}": v for (a, b), v in st.items()}}, indent=1))
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------ compare

def cmd_compare(a):
    import partb_open_items as P
    print(f"ARGV: {' '.join(sys.argv)}")
    rep = Path("outputs/reports")
    names = {"base": f"{STEM}_goesbase.parquet", "bug": f"{STEM}_goes_dqfbug.parquet",
             "MN_first": f"{STEM}_goes_ruleMNrecomp.parquet", "MN_train": f"{STEM}_goes.parquet"}
    print("arms: base = baseline (no GOES); bug = August run, v1 cube; MN_first = rule MN as first scored "
          "(scaling from the rule MN cube); MN_train = rule MN with the training scaling")
    j = None
    for k, f in names.items():
        x = load(rep / f, k)
        j = x if j is None else j.join(x, on=["station_id", "t_ns"], how="inner")
    yc = [f"y_{k}" for k in names]
    yv = j.select(yc).to_numpy()
    if np.nanmax(np.abs(yv - yv[:, :1])) > 1e-6:
        die("observed values differ between the dumps")
    j = j.filter(pl.all_horizontal(pl.col(list(names) + yc[:1]).is_finite()))
    t = j["t_ns"].to_numpy()
    y = j[yc[0]].to_numpy()
    print(f"station-hours present and finite in all four: {j.height:,}")
    e = {k: j[k].to_numpy() - y for k in names}
    _, st = np.unique(j["station_id"].to_numpy(), return_inverse=True)
    nst = int(st.max()) + 1
    g16 = t < P.SEAM_NS
    dd = j["MN_train"].to_numpy()[g16] - j["bug"].to_numpy()[g16]
    same16 = float(np.mean(np.abs(dd) < 1e-6))
    print(f"\nGOES-16 era, MN_train minus bug run: {100 * same16:.2f}% of {g16.sum():,} station-hours identical, "
          f"max |diff| {np.abs(dd).max():.4f} W m-2")
    dd2 = j["MN_first"].to_numpy()[g16] - j["bug"].to_numpy()[g16]
    print(f"GOES-16 era, MN_first minus bug run:  {100 * np.mean(np.abs(dd2) < 1e-6):.2f}% identical, "
          f"max |diff| {np.abs(dd2).max():.4f} W m-2 (the rescaling)")

    blocks = (t - t.min()) // (a.block_days * P.NS_DAY)
    rng = np.random.default_rng(a.seed)
    rows = []
    for name, msk in P.solar_strata(t):
        n = int(msk.sum())
        if not n:
            continue
        pt = {k: P.bf_point(e[k][msk], st[msk], nst) for k in e}
        ub, bi = np.unique(blocks[msk], return_inverse=True)
        nb = len(ub)
        key = bi * nst + st[msk]
        N = np.bincount(key, minlength=nb * nst).reshape(nb, nst).astype(float)
        W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=a.n_boot).astype(float)
        bw = {}
        for k in ("base", "MN_first", "MN_train"):
            s1 = np.bincount(key, weights=e[k][msk], minlength=nb * nst).reshape(nb, nst)
            s2 = np.bincount(key, weights=e[k][msk] ** 2, minlength=nb * nst).reshape(nb, nst)
            bw[k] = P.bf_weighted(W, N, s1, s2)[0]
        dT = 100 * (bw["MN_train"] - bw["base"]) / bw["base"]
        dF = 100 * (bw["MN_first"] - bw["base"]) / bw["base"]
        r = {"stratum": name, "n": n, "n_blocks": nb}
        for k in names:
            r[f"bf_{k}"] = pt[k][0]
            r[f"bias_{k}"] = pt[k][1]
            r[f"delta_{k}"] = 100 * (pt[k][0] - pt["base"][0]) / pt["base"][0] if k != "base" else 0.0
        r["delta_MN_train_lo"], r["delta_MN_train_hi"] = np.percentile(dT, [2.5, 97.5])
        r["train_minus_first"] = r["delta_MN_train"] - r["delta_MN_first"]
        r["train_minus_first_lo"], r["train_minus_first_hi"] = np.percentile(dT - dF, [2.5, 97.5])
        sm = st[msk]
        ns = np.bincount(sm, minlength=nst).astype(float)
        has = ns > 1
        sv = {}
        for k in ("base", "MN_train"):
            ek = e[k][msk]
            m1 = np.bincount(sm, weights=ek, minlength=nst) / np.maximum(ns, 1)
            m2 = np.bincount(sm, weights=ek ** 2, minlength=nst) / np.maximum(ns, 1)
            sv[k] = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
        r["stations"] = int(has.sum())
        r["stations_improve_MN_train"] = int(np.sum(sv["MN_train"][has] < sv["base"][has]))
        rows.append(r)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "compare.csv", index=False)

    print("\n== change in bias-free RMSE against the baseline arm, % (per-station bias removal; 95% interval "
          f"for MN_train from {a.n_boot} replicates of {a.block_days}-day blocks, seed {a.seed}) ==")
    print(f"{'stratum':13}{'n':>8}{'base':>8}{'bug':>8}{'MN_first':>10}{'MN_train':>10}{'  MN_train 95%':>17}"
          f"{'train-first':>13}{'  95%':>17}{'stations':>10}{'bias base/first/train':>24}")
    for _, r in res.iterrows():
        print(f"{r['stratum']:13}{int(r['n']):8d}{r['bf_base']:8.2f}{r['delta_bug']:+8.2f}{r['delta_MN_first']:+10.2f}"
              f"{r['delta_MN_train']:+10.2f}  [{r['delta_MN_train_lo']:+6.2f}, {r['delta_MN_train_hi']:+6.2f}]"
              f"{r['train_minus_first']:+13.2f}  [{r['train_minus_first_lo']:+6.2f}, {r['train_minus_first_hi']:+6.2f}]"
              f"{int(r['stations_improve_MN_train']):6d}/{int(r['stations']):<3d}"
              f"{r['bias_base']:+8.2f}/{r['bias_MN_first']:+.2f}/{r['bias_MN_train']:+.2f}")
    g = res.set_index("stratum")
    print("\nsummary:")
    print(f"  GOES-16 era: MN_train equals the bug run on {100 * same16:.2f}% of station-hours "
          f"({g.loc['GOES-16 era', 'delta_MN_train']:+.2f}%; MN_first had {g.loc['GOES-16 era', 'delta_MN_first']:+.2f}%)")
    for s in ("GOES-19 era", "overall"):
        print(f"  {s}: {g.loc[s, 'delta_MN_train']:+.2f}% [{g.loc[s, 'delta_MN_train_lo']:+.2f}, "
              f"{g.loc[s, 'delta_MN_train_hi']:+.2f}] with the training scaling, against "
              f"{g.loc[s, 'delta_MN_first']:+.2f}% as first scored; change {g.loc[s, 'train_minus_first']:+.2f} points "
              f"[{g.loc[s, 'train_minus_first_lo']:+.2f}, {g.loc[s, 'train_minus_first_hi']:+.2f}]")
    print(f"wrote {OUT}/compare.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rebuild")
    s.add_argument("--keep-tmp", action="store_true")
    s = sub.add_parser("gate")
    s.add_argument("--start", required=True)
    s.add_argument("--end", required=True)
    s.add_argument("--sat-tag", required=True)
    s.add_argument("--base-tag", required=True)
    s.add_argument("--mn", default=f"outputs/reports/{STEM}_goes_ruleMN.parquet")
    s = sub.add_parser("compare")
    s.add_argument("--block-days", type=int, default=3)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()
    {"rebuild": cmd_rebuild, "gate": cmd_gate, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
