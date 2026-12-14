#!/usr/bin/env python3
"""
make_table5.py - Part B 5d: the solar A/B verdict from the two dumped
prediction parquets, using the Part A Table 2 metric definition verbatim
(compare_loo_bf.py docstring, the script that closed Table 2):

    err            = pred - truth
    bias_s         = mean(err) within station s
    bias-free RMSE = sqrt( mean over all rows of (err - bias_{s(row)})^2 )

Rows: overall, per-season (DJF/MAM/JJA/SON), and pre/post the GOES-16 -> 19
handoff (2025-04-04T15Z), the cross-satellite generalization check. The
per-station biases are fit WITHIN each stratum (the same in-sample convention
as Table 2's overall figure, applied stratum-wise and stated as such).

Run from the repo root:
    python scripts/make_table5.py \
        --a outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01_goesbase.parquet \
        --b outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01_goes.parquet \
        --out results_partb/solar_ab/table5.csv
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

SEAM = pd.Timestamp("2025-04-04T15:00", tz="UTC")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def load(p: Path) -> pd.DataFrame:
    raw = pl.read_parquet(p)
    df = raw.to_pandas()
    # unit-robust time decode: dumps produced via numpy datetime64 lists can
    # carry ns-scale integers under a us dtype (year ~57000 symptom); sniff
    # the epoch unit from magnitude instead of trusting the declared dtype.
    ti = raw["time"].cast(pl.Int64).to_numpy()
    m = float(np.abs(ti).max())
    unit = "s" if m < 1e11 else "ms" if m < 1e14 else "us" if m < 1e17 else "ns"
    t = pd.Series(pd.to_datetime(ti, unit=unit, utc=True))
    if not (pd.Timestamp("2000-01-01", tz="UTC") < t.min()
            and t.max() < pd.Timestamp("2100-01-01", tz="UTC")):
        raise SystemExit(f"time decode failed for {p}: {t.min()} .. {t.max()}")
    df["time"] = t
    df["err"] = df["y_pred"] - df["y_true"]
    df["season"] = t.dt.month.map(SEASON)
    df["seam"] = np.where(t < SEAM, "pre-handoff", "post-handoff")
    df["month"] = t.dt.strftime("%Y-%m")
    return df


def bf_rmse(df: pd.DataFrame) -> tuple[float, float, float, int]:
    """(bias-free RMSE, raw RMSE, mean bias, n) with per-station bias removal
    fit within the given rows (the Table 2 convention, stratum-wise)."""
    e = df["err"]
    centered = e - df.groupby("station_id")["err"].transform("mean")
    return (float(np.sqrt((centered ** 2).mean())),
            float(np.sqrt((e ** 2).mean())),
            float(e.mean()), int(len(e)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="baseline arm dump (goesbase)")
    ap.add_argument("--b", type=Path, required=True, help="satellite arm dump (goes)")
    ap.add_argument("--out", type=Path, default=Path("results_partb/solar_ab/table5.csv"))
    args = ap.parse_args()

    A = load(args.a)
    B = load(args.b)
    # paired protocol check: identical (station, hour) coverage
    ka = set(zip(A["station_id"], A["time"]))
    kb = set(zip(B["station_id"], B["time"]))
    if ka != kb:
        common = ka & kb
        print(f"WARNING: dumps differ ({len(ka)} vs {len(kb)} rows; "
              f"{len(common)} common); restricting BOTH arms to the "
              f"intersection so the comparison stays paired.")
        A = A[[k in common for k in zip(A["station_id"], A["time"])]]
        B = B[[k in common for k in zip(B["station_id"], B["time"])]]

    rows = []
    months = sorted(A["month"].unique())
    strata = ([("overall", None, None)]
              + [("season", "season", s) for s in ("DJF", "MAM", "JJA", "SON")]
              + [("seam", "seam", s) for s in ("pre-handoff", "post-handoff")]
              + [("month", "month", m) for m in months])
    for kind, col, val in strata:
        sa = A if col is None else A[A[col] == val]
        sb = B if col is None else B[B[col] == val]
        if len(sa) == 0:
            continue
        bfa, rma, ba, na = bf_rmse(sa)
        bfb, rmb, bb, nb = bf_rmse(sb)
        rows.append(dict(stratum=(val or "overall"), n=na,
                         bf_rmse_base=round(bfa, 3), bf_rmse_goes=round(bfb, 3),
                         delta_bf=round(bfb - bfa, 3),
                         delta_bf_pct=round(100 * (bfb - bfa) / bfa, 2),
                         rmse_base=round(rma, 3), rmse_goes=round(rmb, 3),
                         bias_base=round(ba, 3), bias_goes=round(bb, 3)))
    tab = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(args.out.parent), suffix=".tmp")
    with os.fdopen(fd, "w", newline="") as fh:
        tab.to_csv(fh, index=False)
    os.replace(tmp, args.out)
    # per-station paired robustness summary: bias-free RMSE per station per
    # arm (station's own bias removed), delta per station, sign consistency
    def per_station_bf(df):
        g = df.groupby("station_id")["err"]
        cen = df["err"] - g.transform("mean")
        return np.sqrt((cen ** 2).groupby(df["station_id"]).mean())
    sa, sb = per_station_bf(A), per_station_bf(B)
    delta = (sb - sa).dropna()
    n_imp = int((delta < 0).sum())
    st = pd.DataFrame({"bf_rmse_base": sa, "bf_rmse_goes": sb,
                       "delta": sb - sa}).sort_values("delta")
    st_out = args.out.parent / "table5_stations.csv"
    st.to_csv(st_out)
    print(f"\nper-station paired summary: {n_imp}/{len(delta)} stations improve "
          f"with the satellite channels | median per-station delta "
          f"{float(delta.median()):+.3f} W m-2 | full table -> {st_out}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False))
    print(f"\nwrote {args.out}")
    print("negative delta_bf = the satellite channels IMPROVE the solar "
          "analysis (bias-free RMSE, per-station removal, Table 2 convention)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
