#!/usr/bin/env python3
"""
Identify which bias-free RMSE convention produced Table 1 and which produced
elevation_stratification_2024.csv.

Feed it the per-station leave-station-out residuals for the 2024 validation
year. It recomputes the all-station and per-bin numbers under four conventions
and prints which one matches each published artifact.

    python diagnose_biasfree_convention.py \
        --residuals loo_residuals_2024.parquet \
        --strat elevation_stratification_2024.csv

Expected residual columns (override with the flags below):
    station, variable, config, elevation_m, residual
where `config` distinguishes the station-and-terrain baseline from the
HRRR-covariate run, and `residual` is prediction minus observation.
If the file instead carries y_true / y_pred, pass --pred-col and --obs-col
and the residual is formed for you.
"""

import argparse
import sys

import numpy as np
import pandas as pd

BINS = [(0.0, 200.0, "0\u2013200 m"),
        (200.0, 350.0, "200\u2013350 m"),
        (350.0, 1400.0, "350\u20131400 m")]

# Published Table 1 baseline values, for the match report
TABLE1_BASE = {
    "relative_humidity": 6.022,
    "wind_v": 0.759,
    "wind_u": 0.727,
    "dew_point": 0.931,
    "station_pressure": 0.394,
    "air_temperature": 0.905,
    "solar_radiation": 48.71,
}


# ---------------------------------------------------------------- conventions
def pooled_domain_offset(df):
    """One offset for the whole sample, then a single pooled RMS."""
    r = df["residual"].to_numpy()
    return float(np.sqrt(np.mean((r - r.mean()) ** 2)))


def pooled_station_offset(df):
    """One offset per station, then a single pooled RMS over all rows."""
    r = df["residual"] - df.groupby("station")["residual"].transform("mean")
    return float(np.sqrt(np.mean(r.to_numpy() ** 2)))


def mean_of_station_rmse_station_offset(df):
    """Per-station offset, per-station RMSE, then an unweighted mean."""
    per = df.groupby("station")["residual"].apply(
        lambda s: np.sqrt(np.mean((s - s.mean()) ** 2)))
    return float(per.mean())


def mean_of_station_rmse_domain_offset(df):
    """One domain offset, per-station RMSE, then an unweighted mean."""
    mu = df["residual"].mean()
    per = df.groupby("station")["residual"].apply(
        lambda s: np.sqrt(np.mean((s - mu) ** 2)))
    return float(per.mean())


CONVENTIONS = {
    "pooled / domain offset": pooled_domain_offset,
    "pooled / per-station offset": pooled_station_offset,
    "mean-of-station / per-station offset": mean_of_station_rmse_station_offset,
    "mean-of-station / domain offset": mean_of_station_rmse_domain_offset,
}


def assign_bin(e):
    for lo, hi, name in BINS:
        if lo <= e < hi:
            return name
    return None


def best_match(target, values, tol_frac=0.01):
    """Return (label, relative error) for the closest convention."""
    scored = sorted(((abs(v - target) / max(abs(target), 1e-12), k)
                     for k, v in values.items()))
    rel, label = scored[0]
    return label, rel, rel <= tol_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residuals", required=True,
                    help="parquet or csv of per-station LOO residuals, 2024")
    ap.add_argument("--strat", default="elevation_stratification_2024.csv")
    ap.add_argument("--station-col", default="station")
    ap.add_argument("--variable-col", default="variable")
    ap.add_argument("--config-col", default="config")
    ap.add_argument("--elev-col", default="elevation_m")
    ap.add_argument("--residual-col", default="residual")
    ap.add_argument("--pred-col", default=None)
    ap.add_argument("--obs-col", default=None)
    ap.add_argument("--baseline-config", default=None,
                    help="value of the config column identifying the "
                         "station-and-terrain baseline; if omitted and only "
                         "one config is present, that one is used")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="relative tolerance counted as a match (default 1%%)")
    args = ap.parse_args()

    path = args.residuals
    df = (pd.read_parquet(path) if path.endswith((".parquet", ".pq"))
          else pd.read_csv(path))

    ren = {args.station_col: "station", args.variable_col: "variable",
           args.elev_col: "elevation_m"}
    if args.config_col in df.columns:
        ren[args.config_col] = "config"
    df = df.rename(columns=ren)

    if args.pred_col and args.obs_col:
        df["residual"] = df[args.pred_col] - df[args.obs_col]
    else:
        df = df.rename(columns={args.residual_col: "residual"})

    need = {"station", "variable", "elevation_m", "residual"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"residual file is missing columns: {sorted(missing)}\n"
                 f"columns present: {sorted(df.columns)}")

    if "config" in df.columns:
        configs = sorted(df["config"].dropna().unique())
        if args.baseline_config:
            base_cfg = args.baseline_config
        elif len(configs) == 1:
            base_cfg = configs[0]
        else:
            sys.exit(f"multiple configs present {configs}; "
                     f"pass --baseline-config")
        df = df[df["config"] == base_cfg]
        print(f"baseline config: {base_cfg}\n")

    df = df.dropna(subset=["residual", "elevation_m"])
    df["elev_bin"] = df["elevation_m"].map(assign_bin)

    strat = pd.read_csv(args.strat)
    strat["variable"] = strat["variable"].str.strip()
    strat["elev_bin"] = strat["elev_bin"].str.strip()

    # ------------------------------------------------------- all-station test
    print("=" * 78)
    print("ALL-STATION  (target: the Base column of Table 1)")
    print("=" * 78)
    print(f"{'variable':20s} {'Table 1':>9s} " +
          " ".join(f"{k.split(' / ')[0][:6]}/{k.split(' / ')[1][:9]:>9s}"
                   for k in CONVENTIONS))
    all_votes = []
    for var, sub in df.groupby("variable"):
        if var not in TABLE1_BASE:
            continue
        vals = {k: f(sub) for k, f in CONVENTIONS.items()}
        label, rel, ok = best_match(TABLE1_BASE[var], vals, args.tol)
        all_votes.append((var, label, rel, ok))
        row = " ".join(f"{vals[k]:16.4f}" for k in CONVENTIONS)
        print(f"{var:20s} {TABLE1_BASE[var]:9.3f} {row}")
        print(f"{'':20s} {'closest ->':>9s} {label}  (rel err {rel:.2%})"
              f"{'' if ok else '   NO CONVENTION MATCHES'}")
    print()

    # ----------------------------------------------------------- per-bin test
    print("=" * 78)
    print("PER BIN  (target: biasfree_rmse_base in the stratification CSV)")
    print("=" * 78)
    bin_votes = []
    for (var, b), sub in df.groupby(["variable", "elev_bin"]):
        row = strat[(strat.variable == var) & (strat.elev_bin == b)]
        if row.empty:
            continue
        target = float(row["biasfree_rmse_base"].iloc[0])
        vals = {k: f(sub) for k, f in CONVENTIONS.items()}
        label, rel, ok = best_match(target, vals, args.tol)
        bin_votes.append((var, b, label, rel, ok))
        print(f"{var:20s} {b:12s} csv={target:9.4f}  "
              f"closest={label:38s} rel={rel:6.2%}"
              f"{'' if ok else '  NO MATCH'}")
        print(f"{'':33s} " +
              "  ".join(f"{k.split(' / ')[0][:6]}={vals[k]:.4f}"
                        for k in CONVENTIONS))
    print()

    # ------------------------------------------------------------- conclusion
    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    if all_votes:
        w = pd.Series([v[1] for v in all_votes]).value_counts()
        print(f"Table 1 convention        : {w.index[0]}  "
              f"({w.iloc[0]}/{len(all_votes)} variables)")
        bad = [v[0] for v in all_votes if not v[3]]
        if bad:
            print(f"  no clean match for      : {bad}")
    if bin_votes:
        w = pd.Series([v[2] for v in bin_votes]).value_counts()
        print(f"Stratification convention : {w.index[0]}  "
              f"({w.iloc[0]}/{len(bin_votes)} cells)")
        bad = [(v[0], v[1]) for v in bin_votes if not v[4]]
        if bad:
            print(f"  no clean match for      : {bad}")

    # sample accounting, which settles the third hypothesis
    print()
    print("sample accounting (hours per variable):")
    tot = df.groupby("variable").size()
    inbin = df.dropna(subset=["elev_bin"]).groupby("variable").size()
    nst = df.groupby("variable")["station"].nunique()
    nst_bin = df.dropna(subset=["elev_bin"]).groupby("variable")["station"].nunique()
    for var in sorted(tot.index):
        print(f"  {var:20s} hours all={tot[var]:>9,d}  "
              f"in-bin={inbin.get(var, 0):>9,d}  "
              f"stations all={nst[var]:>3d}  in-bin={nst_bin.get(var, 0):>3d}")


if __name__ == "__main__":
    main()
