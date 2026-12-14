#!/usr/bin/env python3
"""
make_fig7.py - Part B Fig. 7: the long-outage case study. Selects a type-C
synthetic outage from the verification campaign (default: the 168 h gap with
the largest observed air-temperature swing inside the gap, the frontal-passage
signature; override with --gap-id), and plots observed truth, the CSDI
reconstruction, the deployed conformal band, the outage-recalibrated band
(per-variable q-hat refit on even-gap_id conformity scores, the Section 5c
procedure), and the k-nearest neighbor-mean baseline.

Run from the repo root after the 5c campaign:
    python scripts/make_fig7.py --outdir results_partb/gapfill_verif \
        --cache data/cache/stations.parquet --out figures/fig7_case_study.pdf
"""

from __future__ import annotations

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

VAR = "T"                      # cache short name; label below stays human
VAR_LABEL = "Air temperature (deg C)"


def per_var_qhat2(truth_f: pd.DataFrame, var: str) -> float:
    g = truth_f[(truth_f["cls"] == "C") & (truth_f["variable"] == var)
                & (truth_f["gap_id"] % 2 == 0)].dropna(subset=["filled", "imp_sigma"])
    E = (g["value"] - g["filled"]).abs() - g["imp_sigma"]
    n = len(E)
    if n == 0:
        raise SystemExit(
            f"no calibration rows for variable '{var}'; variables present: "
            f"{sorted(truth_f['variable'].unique().tolist())}")
    q = min(1.0, math.ceil((n + 1) * 0.90) / n)
    return float(np.quantile(E, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results_partb/gapfill_verif")
    ap.add_argument("--cache", default="data/cache/stations.parquet")
    ap.add_argument("--out", default="figures/fig7_case_study.pdf")
    ap.add_argument("--gap-id", type=int, default=-1)
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--sites-csv", default="KYmesDATA_2021_2025/KYMN_Fall2025_Sites.csv")
    args = ap.parse_args()

    truth = pl.read_parquet(f"{args.outdir}/truth.parquet").to_pandas()
    truth["time"] = pd.to_datetime(truth["time"], utc=True)
    filled = pl.read_parquet(f"{args.outdir}/sandbox_gapfilled.parquet")
    keep = [c for c in ("station_id", "time", "variable", "value_filled",
                        "imp_sigma") if c in filled.columns]
    f = filled.select(keep).to_pandas()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    d = truth.merge(f, on=["station_id", "time", "variable"], how="left")
    d = d.rename(columns={"value_filled": "filled"})

    qhat2 = per_var_qhat2(d, VAR)
    print(f"outage-recalibrated qhat2[{VAR}] = {qhat2:+.3f}")

    # selection: 168 h type-C gap, odd gap_id (held-out half), largest T swing
    cand = d[(d["cls"] == "C") & (d["dur_h"] == 168) & (d["variable"] == VAR)
             & (d["gap_id"] % 2 == 1)]
    if args.gap_id >= 0:
        gid = args.gap_id
    else:
        swing = cand.groupby("gap_id")["value"].agg(lambda v: v.max() - v.min())
        gid = int(swing.idxmax())
        print(f"selected gap_id {gid} (T swing {swing.max():.1f} K); "
              f"top 5 alternatives:\n{swing.sort_values(ascending=False).head()}")
    g = d[(d["gap_id"] == gid) & (d["variable"] == VAR)].sort_values("time")
    sid = g["station_id"].iloc[0]

    # neighbor-mean baseline from the observed cache
    cache = pl.read_parquet(args.cache)
    m = pd.read_csv(args.sites_csv)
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
    i0 = int(m.index[m["sid"] == sid][0])
    _, idx = tree.query(pts[i0], k=min(args.k_neighbors + 1, len(m)))
    nb = [m["sid"].iloc[j] for j in np.atleast_1d(idx) if j != i0]
    obs = (cache.filter(pl.col("is_valid") & (pl.col("variable") == VAR)
                        & pl.col("station_id").is_in(nb))
                .select("station_id", "time", "value").to_pandas())
    obs["time"] = pd.to_datetime(obs["time"], utc=True)
    nbm = obs.groupby("time")["value"].mean()
    g = g.set_index("time")
    g["nbr_mean"] = nbm.reindex(g.index)

    lo_d, hi_d = g["filled"] - g["imp_sigma"], g["filled"] + g["imp_sigma"]
    w2 = g["imp_sigma"] + qhat2
    lo_r, hi_r = g["filled"] - w2, g["filled"] + w2

    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.fill_between(g.index, lo_r, hi_r, color="#33658A", alpha=0.16,
                    label="recalibrated 90% band")
    ax.fill_between(g.index, lo_d, hi_d, color="#33658A", alpha=0.35,
                    label="deployed 90% band")
    ax.plot(g.index, g["filled"], color="#33658A", lw=1.6, label="CSDI reconstruction")
    ax.plot(g.index, g["nbr_mean"], color="#666666", lw=1.2, ls="--",
            label=f"{args.k_neighbors}-neighbor mean")
    ax.plot(g.index, g["value"], color="k", lw=1.4, label="observed truth")
    ax.set_ylabel(VAR_LABEL)
    ax.set_xlabel("")
    ax.set_title(f"168 h synthetic outage at {sid} (gap {gid}): reconstruction "
                 f"and uncertainty", fontsize=10)
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    fig.autofmt_xdate()
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250, bbox_inches="tight")
    print(f"wrote {args.out} (+ .png)")


if __name__ == "__main__":
    main()
