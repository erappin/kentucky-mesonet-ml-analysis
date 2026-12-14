#!/usr/bin/env python3
"""
verify_gapfill.py - Part B deliverable (iii) / Results 5c: verification of the
shipped gap-filling pipeline by synthetic outages carved from observed data.

Architecture: this harness NEVER reimplements the filler. It (1) PLANs
synthetic outages against the pinned corrected cache, (2) INJECTs them into a
sandbox copy using the exact missingness encoding the router reads (value ->
null, is_valid -> False; whole-station outage -> types A/B/C by duration,
single-variable outage -> type D), after which scripts/fill_gaps_csdi.py runs
on the sandbox as a subprocess (the production path, verbatim), and then
(3) SCOREs the filled output against the held-out truth.

Cache pin: --cache must be the corrected cache. The harness verifies the
corrected-precip signature (VEST 41,669 / CROP 42,186 valid precip rows) and
refuses the defective pre-fix cache (VEST 43,763 / CROP 43,824).

Subcommands:
  plan    build the outage plan (CSV) under class/duration/season constraints
  inject  write sandbox cache + truth parquet from the plan
  score   score filled output vs truth; write Table 4 CSVs

Typical sequence (run_verify_gapfill.sh orchestrates):
  python scripts/verify_gapfill.py plan   --cache data/cache/stations.parquet \
      --outdir results_partb/gapfill_verif
  python scripts/verify_gapfill.py inject --cache data/cache/stations.parquet \
      --outdir results_partb/gapfill_verif
  python scripts/fill_gaps_csdi.py --in-cache  results_partb/gapfill_verif/sandbox_cache.parquet \
                                   --out-cache results_partb/gapfill_verif/sandbox_gapfilled.parquet
  python scripts/verify_gapfill.py score  --cache data/cache/stations.parquet \
      --outdir results_partb/gapfill_verif
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

# corrected-cache signature (gate 0, 2026-08-04): valid precip rows
CORRECT_SIG = {"VEST": 41_669, "CROP": 42_186}
DEFECT_SIG = {"VEST": 43_763, "CROP": 43_824}

CLASSES = [  # (label, hours, whole_station)
    ("A", 1, True),
    ("B", 6, True), ("B", 12, True), ("B", 24, True),
    ("C", 48, True), ("C", 96, True), ("C", 168, True),
    ("D", 24, False),
]
SEQ_LEN_H = 72          # CSDI context; margin on each side of every gap
PAD_H = SEQ_LEN_H + 24  # non-overlap padding per station
MIN_CTX_VALID = 0.90    # required valid fraction over each context margin
EXPECTED_FLAG = {"A": 1, "B": 2, "C": 3, "D": 4}  # verified at score time


def atomic_write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    df.write_parquet(tmp)
    os.replace(tmp, path)


def check_cache_pin(cache: Path) -> None:
    """Refuse to run against anything but the corrected cache."""
    agg = (pl.scan_parquet(cache)
             .filter((pl.col("variable") == "precip") & pl.col("is_valid")
                     & pl.col("station_id").is_in(list(CORRECT_SIG)))
             .group_by("station_id").len().collect())
    got = {r["station_id"]: r["len"] for r in agg.to_dicts()}
    if got == DEFECT_SIG:
        sys.exit(f"REFUSED: {cache} carries the DEFECTIVE precip signature "
                 f"{got}; pin the corrected cache (data/cache/stations.parquet).")
    if got != CORRECT_SIG:
        sys.exit(f"REFUSED: {cache} precip signature {got} matches neither the "
                 f"corrected {CORRECT_SIG} nor the known-defective cache; "
                 f"identify it before verification.")
    print(f"cache pin OK: corrected-precip signature confirmed ({got})")


def load_validity(cache: Path) -> pd.DataFrame:
    """Hourly per-(station, variable) validity as a pivoted boolean frame."""
    df = (pl.scan_parquet(cache)
            .select("station_id", "time", "variable", "is_valid")
            .collect())
    return df


def season_of(ts: pd.Timestamp) -> str:
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[ts.month]


# --------------------------------------------------------------------- plan

def cmd_plan(args):
    check_cache_pin(args.cache)
    rng = np.random.default_rng(args.seed)
    lf = pl.scan_parquet(args.cache)
    variables = sorted(lf.select("variable").unique().collect()["variable"].to_list())
    stations = sorted(lf.select("station_id").unique().collect()["station_id"].to_list())
    print(f"{len(stations)} stations, {len(variables)} variables")

    # station-hour validity count (whole-station gaps need broadly-valid context)
    v = (lf.filter(pl.col("is_valid"))
           .group_by("station_id", "time").len().collect()
           .rename({"len": "n_valid_vars"}))
    v = v.to_pandas()
    v["time"] = pd.to_datetime(v["time"], utc=True)
    nv = v.pivot_table(index="time", columns="station_id",
                       values="n_valid_vars", aggfunc="first").sort_index()
    nv = nv.asfreq("h")          # explicit hourly grid; missing hours -> NaN
    if args.t_min:
        nv = nv.loc[pd.Timestamp(args.t_min, tz="UTC"):]
    if args.t_max:
        nv = nv.loc[:pd.Timestamp(args.t_max, tz="UTC")]
    full_thresh = max(1, int(0.8 * len(variables)))   # "station broadly up"
    up = (nv.fillna(0) >= full_thresh)

    # neighbor sets for concurrency rule (overlapping gaps must be
    # neighbor-independent so one gap cannot degrade another's fill)
    meta = None
    neigh: dict[str, set] = {s: set() for s in stations}
    sites = args.sites_csv
    if sites.exists():
        m = pd.read_csv(sites)
        idc = [c for c in m.columns if "station" in c.lower() or c.lower() in ("stid", "site_id", "id")]
        latc = [c for c in m.columns if "lat" in c.lower()]
        lonc = [c for c in m.columns if "lon" in c.lower()]
        if idc and latc and lonc:
            m = m.rename(columns={idc[0]: "sid", latc[0]: "lat", lonc[0]: "lon"})
            m = m[m["sid"].isin(stations)].reset_index(drop=True)
            from scipy.spatial import cKDTree
            xyz = np.deg2rad(m[["lat", "lon"]].to_numpy())
            pts = np.c_[np.cos(xyz[:, 0]) * np.cos(xyz[:, 1]),
                        np.cos(xyz[:, 0]) * np.sin(xyz[:, 1]),
                        np.sin(xyz[:, 0])]
            tree = cKDTree(pts)
            k = min(args.k_neighbors + 1, len(m))
            _, idx = tree.query(pts, k=k)
            for i, sid in enumerate(m["sid"]):
                neigh[sid] = {m["sid"].iloc[j] for j in np.atleast_1d(idx[i]) if j != i}
            meta = m
            print(f"neighbor sets built (k={k - 1}) for {len(m)} stations")
    if meta is None:
        print("WARNING: sites csv not usable; concurrency rule falls back to "
              "no time-overlap between any two gaps (stricter, fewer gaps).")

    hours = nv.index
    picked = []          # rows of the plan
    busy: dict[str, list] = {s: [] for s in stations}   # per-station [t0,t1) padded
    active: list = []    # (t0, t1, station) accepted, for the concurrency rule

    # start-index pools per season (direct sampling, no rejection)
    seas = pd.Series([season_of(t) for t in hours], index=hours)
    lo, hi = SEQ_LEN_H, len(hours) - max(d for _, d, _ in CLASSES) - SEQ_LEN_H
    pool = {s: np.array([i for i in range(lo, hi) if seas.iloc[i] == s])
            for s in ("DJF", "MAM", "JJA", "SON")}

    def conflicts(sid, t0, t1):
        for (a0, a1) in busy[sid]:
            if t0 < a1 and a0 < t1:
                return True
        for (a0, a1, other) in active:
            if t0 < a1 and a0 < t1:
                if meta is None:
                    return True
                if other in neigh[sid] or sid in neigh[other] or other == sid:
                    return True
        return False

    per_cell = args.per_cell
    # allocate LONGEST classes first: long gaps have the largest padded
    # footprints and are the scarce resource; short gaps fit anywhere later
    for label, dur, whole in sorted(CLASSES, key=lambda c: -c[1]):
        for season in ("DJF", "MAM", "JJA", "SON"):
            got = 0
            tries = 0
            if len(pool[season]) == 0:
                print(f"  {label}-{dur:>3}h {season}: 0/{per_cell} "
                      f"(season absent from cache)")
                continue
            while got < per_cell and tries < args.max_tries:
                tries += 1
                sid = stations[int(rng.integers(len(stations)))]
                if sid not in up.columns:
                    continue
                i = int(rng.choice(pool[season]))
                t0 = hours[i]
                t1 = t0 + pd.Timedelta(hours=dur)
                p0 = t0 - pd.Timedelta(hours=PAD_H)
                p1 = t1 + pd.Timedelta(hours=PAD_H)
                # context requirement: station broadly up through gap + margins
                w = up.loc[t0 - pd.Timedelta(hours=SEQ_LEN_H):
                           t1 + pd.Timedelta(hours=SEQ_LEN_H), sid]
                if len(w) == 0 or w.mean() < MIN_CTX_VALID:
                    continue
                gap_frac = up.loc[t0:t1 - pd.Timedelta(hours=1), sid]
                if len(gap_frac) == 0 or gap_frac.mean() < MIN_CTX_VALID:
                    continue   # need real observations inside the gap to score
                if conflicts(sid, p0, p1):
                    continue
                var = "" if whole else str(rng.choice(
                    [x for x in variables if x != "precip"]))
                picked.append(dict(gap_id=len(picked), cls=label, dur_h=dur,
                                   whole=int(whole), station_id=sid,
                                   t0=t0.isoformat(), t1=t1.isoformat(),
                                   season=season, variable=var))
                busy[sid].append((p0, p1))
                active.append((p0, p1, sid))
                got += 1
            print(f"  {label}-{dur:>3}h {season}: {got}/{per_cell} "
                  f"(tries {tries})")

    plan = pl.DataFrame(picked)
    out = args.outdir / "gap_plan.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    plan.write_csv(out)
    print(f"plan: {plan.height} gaps -> {out} (seed {args.seed})")


# ------------------------------------------------------------------- inject

def cmd_inject(args):
    check_cache_pin(args.cache)
    plan = pl.read_csv(args.outdir / "gap_plan.csv")
    df = pl.read_parquet(args.cache)
    if args.t_min:
        df = df.filter(pl.col("time") >= pd.Timestamp(args.t_min, tz="UTC"))
    if args.t_max:
        df = df.filter(pl.col("time") < pd.Timestamp(args.t_max, tz="UTC"))
    df = df.with_columns(pl.col("time").dt.replace_time_zone("UTC")
                         if df["time"].dtype.time_zone is None else pl.col("time"))
    hit_any = pl.lit(False)
    truth_parts = []
    for r in plan.to_dicts():
        t0 = pd.Timestamp(r["t0"])
        t1 = pd.Timestamp(r["t1"])
        cond = ((pl.col("station_id") == r["station_id"])
                & (pl.col("time") >= t0) & (pl.col("time") < t1))
        if not r["whole"]:
            cond = cond & (pl.col("variable") == r["variable"])
        tr = df.filter(cond & pl.col("is_valid")).select(
            "station_id", "time", "variable", "value")
        tr = tr.with_columns(pl.lit(r["gap_id"]).alias("gap_id"),
                             pl.lit(r["cls"]).alias("cls"),
                             pl.lit(r["dur_h"]).alias("dur_h"),
                             pl.lit(r["season"]).alias("season"))
        truth_parts.append(tr)
        hit_any = hit_any | cond
    truth = pl.concat(truth_parts)
    df = df.with_columns(
        pl.when(hit_any).then(False).otherwise(pl.col("is_valid")).alias("is_valid"),
        pl.when(hit_any).then(None).otherwise(pl.col("value")).alias("value"))
    atomic_write(df, args.outdir / "sandbox_cache.parquet")
    atomic_write(truth, args.outdir / "truth.parquet")
    n_null = truth.height
    print(f"sandbox: {args.outdir/'sandbox_cache.parquet'} "
          f"({n_null} scored slots nulled across {plan.height} gaps)")
    print(f"truth:   {args.outdir/'truth.parquet'}")
    print("next: run scripts/fill_gaps_csdi.py --in-cache sandbox_cache.parquet "
          "--out-cache sandbox_gapfilled.parquet")


# -------------------------------------------------------------------- score

def _neighbor_mean_baseline(cache: pl.DataFrame, truth: pd.DataFrame,
                            k: int, sites_csv: Path) -> pd.Series:
    """Plain k-nearest-neighbor mean of concurrently observed values, from the
    TRUTH cache (what a naive filler could have used). NaN where no neighbor."""
    m = pd.read_csv(sites_csv)
    idc = [c for c in m.columns if "station" in c.lower() or c.lower() in ("stid", "site_id", "id")][0]
    latc = [c for c in m.columns if "lat" in c.lower()][0]
    lonc = [c for c in m.columns if "lon" in c.lower()][0]
    m = m.rename(columns={idc: "sid", latc: "lat", lonc: "lon"})
    from scipy.spatial import cKDTree
    stations = sorted(cache["station_id"].unique().to_list())
    m = m[m["sid"].isin(stations)].reset_index(drop=True)
    ll = np.deg2rad(m[["lat", "lon"]].to_numpy())
    pts = np.c_[np.cos(ll[:, 0]) * np.cos(ll[:, 1]),
                np.cos(ll[:, 0]) * np.sin(ll[:, 1]), np.sin(ll[:, 0])]
    tree = cKDTree(pts)
    kk = min(k + 1, len(m))
    _, idx = tree.query(pts, k=kk)
    nb = {m["sid"].iloc[i]: [m["sid"].iloc[j] for j in np.atleast_1d(idx[i]) if j != i]
          for i in range(len(m))}
    obs = (cache.filter(pl.col("is_valid"))
                .select("station_id", "time", "variable", "value")
                .to_pandas())
    obs["time"] = pd.to_datetime(obs["time"], utc=True)
    piv = obs.pivot_table(index=["time", "variable"], columns="station_id",
                          values="value", aggfunc="first")
    out = np.full(len(truth), np.nan)
    key = list(zip(pd.to_datetime(truth["time"], utc=True), truth["variable"]))
    for i, ((t, v), sid) in enumerate(zip(key, truth["station_id"])):
        try:
            row = piv.loc[(t, v)]
        except KeyError:
            continue
        vals = row.reindex(nb.get(sid, [])).dropna()
        if len(vals):
            out[i] = float(vals.mean())
    return pd.Series(out, index=truth.index, name="nbr_mean")


def cmd_score(args):
    check_cache_pin(args.cache)
    truth = pl.read_parquet(args.outdir / "truth.parquet").to_pandas()
    truth["time"] = pd.to_datetime(truth["time"], utc=True)
    filled = pl.read_parquet(args.outdir / "sandbox_gapfilled.parquet")
    cols = filled.columns
    print(f"filled columns: {cols}")
    valcol = "value_filled" if "value_filled" in cols else "value"
    keep = ["station_id", "time", "variable", valcol]
    for extra in ("imp_flag", "imp_sigma", "sigma", "value_sigma", "lo", "hi",
                  "value_lo", "value_hi"):
        if extra in cols:
            keep.append(extra)
    f = filled.select(keep).to_pandas()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    d = truth.merge(f, on=["station_id", "time", "variable"], how="left",
                    suffixes=("", "_f"))
    d = d.rename(columns={valcol: "filled"})
    n_missing = int(d["filled"].isna().sum())
    if n_missing:
        print(f"WARNING: {n_missing}/{len(d)} scored slots have no filled value")

    # router verification: expected class vs imp_flag (report, never assume)
    if "imp_flag" in d.columns:
        ct = pd.crosstab(d["cls"], d["imp_flag"], dropna=False)
        print("\nrouter cross-tab (rows=planned class, cols=imp_flag; "
              f"expected mapping {EXPECTED_FLAG}):\n{ct}")
        ct.to_csv(args.outdir / "router_crosstab.csv")

    # baselines on type-C gaps
    cache = pl.read_parquet(args.cache)
    cmask = d["cls"] == "C"
    if cmask.any():
        # persistence: last valid value before each gap start, per gap/variable
        obs = (cache.filter(pl.col("is_valid"))
                    .select("station_id", "time", "variable", "value")
                    .to_pandas())
        obs["time"] = pd.to_datetime(obs["time"], utc=True)
        pers = np.full(len(d), np.nan)
        for gid, g in d[cmask].groupby("gap_id"):
            sid = g["station_id"].iloc[0]
            t0 = g["time"].min()
            prior = obs[(obs["station_id"] == sid) & (obs["time"] < t0)]
            last = prior.sort_values("time").groupby("variable")["value"].last()
            for i, row in g.iterrows():
                pers[d.index.get_loc(i)] = last.get(row["variable"], np.nan)
        d["persistence"] = pers
        d.loc[cmask, "nbr_mean"] = _neighbor_mean_baseline(
            cache, d[cmask], args.k_neighbors, args.sites_csv).to_numpy()

    # metrics
    z90 = 1.6449

    # ---- outage-conditional conformal recalibration (type C) ----
    # The shipped q-hat was fitted on the pipeline's own calibration masking
    # and (Results 5c) undercovers real multi-day outages badly. Demonstrate
    # the repair: split gaps by parity of gap_id, refit a per-variable additive
    # q-hat on the calibration half's conformity scores E = |y - filled| -
    # sigma (the +-sigma band score), and report test-half coverage with the
    # band sigma + qhat2. Same finite-sample guarantee, calibration
    # distribution now MATCHES the deployment condition (long outages).
    recal = {}
    cmask_all = d["cls"] == "C"
    if cmask_all.any() and "imp_sigma" in d.columns:
        cal = cmask_all & (d["gap_id"] % 2 == 0)
        tst = cmask_all & (d["gap_id"] % 2 == 1)
        for var in d.loc[cmask_all, "variable"].unique():
            gc = d[cal & (d["variable"] == var)].dropna(subset=["filled", "imp_sigma"])
            if len(gc) < 50:
                continue
            E = (gc["value"] - gc["filled"]).abs() - gc["imp_sigma"]
            n_c = len(E)
            q = min(1.0, math.ceil((n_c + 1) * 0.90) / n_c)
            recal[var] = float(np.quantile(E, q))
        if recal:
            print(f"\nrecalibrated per-variable qhat2 (outage-conditional, "
                  f"fitted on even gap_ids): { {k: round(v,3) for k,v in recal.items()} }")

    rows = []
    for (cls, dur, var), g in d.groupby(["cls", "dur_h", "variable"]):
        e = g["filled"] - g["value"]
        e = e.dropna()
        if len(e) == 0:
            continue
        row = dict(cls=cls, dur_h=int(dur), variable=var, n_gaps=g["gap_id"].nunique(),
                   n_values=len(e), bias=float(e.mean()),
                   rmse=float(np.sqrt((e ** 2).mean())),
                   rmse_bias_free=float(np.sqrt(((e - e.mean()) ** 2).mean())),
                   mae=float(e.abs().mean()))
        if "imp_sigma" in g.columns and g["imp_sigma"].notna().any():
            s = g["imp_sigma"]
            # SEMANTICS (verified against runner.py + conformal.py): for type C
            # the stored imp_sigma IS the conformal-adjusted half-width of the
            # calibrated band (runner applies the additive q-hat to value+-sigma
            # and stores half the calibrated width back), so the calibrated 90%
            # interval is value +- 1.0*imp_sigma. For A/B/D no conformal is
            # applied; sigma is the raw method sigma and coverage is reported
            # under a Gaussian +-1.645*sigma assumption, flagged as such.
            z = 1.0 if cls == "C" else z90
            lo = g["filled"] - z * s
            hi = g["filled"] + z * s
            inb = ((g["value"] >= lo) & (g["value"] <= hi)).dropna()
            row["cov90"] = float(inb.mean())
            row["mean_width90"] = float((2 * z * s).mean())
            row["interval_semantics"] = (
                "conformal band value+-imp_sigma (verified: runner stores the "
                "calibrated half-width)" if cls == "C" else
                "ASSUMED gaussian value+-1.645*sigma (no conformal for this class)")
            if cls == "C" and var in recal:
                gt = g[(g["gap_id"] % 2 == 1)].dropna(subset=["filled", "imp_sigma"])
                if len(gt) >= 30:
                    w2 = gt["imp_sigma"] + recal[var]
                    inb2 = ((gt["value"] >= gt["filled"] - w2)
                            & (gt["value"] <= gt["filled"] + w2))
                    row["cov90_recal_test"] = float(inb2.mean())
                    row["mean_width90_recal"] = float((2 * w2).mean())
                    row["n_recal_test"] = int(len(gt))
        for base in ("persistence", "nbr_mean"):
            if base in g.columns and g[base].notna().any():
                eb = (g[base] - g["value"]).dropna()
                row[f"rmse_{base}"] = float(np.sqrt((eb ** 2).mean()))
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values(["cls", "dur_h", "variable"])
    outp = args.outdir / "table4_metrics.csv"
    fd, tmp = tempfile.mkstemp(dir=str(args.outdir), suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as fh:
        tab.to_csv(fh, index=False)
    os.replace(tmp, outp)
    print(f"\nwrote {outp} ({len(tab)} rows)")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        agg = (tab.groupby(["cls", "dur_h"])
                  .agg(n_values=("n_values", "sum"),
                       med_rmse_bf=("rmse_bias_free", "median")))
        print(agg)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "inject", "score"])
    ap.add_argument("--cache", type=Path, required=True,
                    help="the PINNED corrected cache (signature-checked)")
    ap.add_argument("--outdir", type=Path,
                    default=Path("results_partb/gapfill_verif"))
    ap.add_argument("--per-cell", type=int, default=19,
                    help="gaps per (class-duration, season) cell; 19 x 4 "
                         "seasons ~ 76 per cell, 8 cells ~ 600 gaps")
    ap.add_argument("--seed", type=int, default=20260804)
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--sites-csv", type=Path,
                    default=Path("KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv"))
    ap.add_argument("--max-tries", type=int, default=20000)
    ap.add_argument("--t-min", default=None,
                    help="ISO date: restrict planning/injection to times >= this "
                         "(smoke slicing; sandbox stays CONTIGUOUS)")
    ap.add_argument("--t-max", default=None,
                    help="ISO date: restrict planning/injection to times < this")
    args = ap.parse_args()
    {"plan": cmd_plan, "inject": cmd_inject, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
