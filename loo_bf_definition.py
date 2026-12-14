#!/usr/bin/env python3
"""loo_bf_definition.py -- identify Table 2's bias-free definition by
parity, then produce the v15 row map.

Candidates computed from each prediction parquet:
  A pooled      : sqrt(rmse^2 - bias^2), single global bias
  B per-station : bias removed per station (in-sample)
  C per-season  : bias removed per season (in-sample)  [bias_correct.py's
                  reported bias-free metric]
  D self-split  : per-season bias FIT on the chronological first half,
                  APPLIED to the second half; corrected test RMSE
                  [bias_correct.py --self-split behavior]

For each candidate, Delta = HRRR - Base on the June parquets is tested
against Table 2 (-0.056 wind_u, -0.068 wind_v). The candidate matching
BOTH exactly at 3 decimals is declared THE definition and applied to
the *_precipfix parquets; the final v15 rows are printed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
RPT = REPO / "outputs" / "reports"
TARGET = {"wind_u": -0.056, "wind_v": -0.068}
SEASON = {12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",
          6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"}


def load(var, tag):
    p = RPT / f"preds_{var}_2024-01-01_2025-01-01_{tag}.parquet"
    df = pl.read_parquet(p).with_columns(
        err=pl.col("y_pred") - pl.col("y_true"),
        season=pl.col("time").dt.month().replace_strict(SEASON))
    return df.drop_nulls("err")


def bf(df, mode):
    e = df["err"].to_numpy()
    if mode == "A":
        return math.sqrt(max(np.mean(e**2) - np.mean(e)**2, 0.0))
    key = "station_id" if mode == "B" else "season"
    if mode in ("B", "C"):
        g = df.group_by(key).agg(n=pl.len(), b=pl.col("err").mean(),
                                 m2=(pl.col("err")**2).mean())
        v = float(((g["m2"] - g["b"]**2) * g["n"]).sum() / len(df))
        return math.sqrt(max(v, 0.0))
    if mode == "D":
        d = df.sort("time")
        half = len(d)//2
        cal, test = d.head(half), d.tail(len(d)-half)
        bmap = dict(cal.group_by("season").agg(b=pl.col("err").mean())
                    .iter_rows())
        corr = test.with_columns(
            e2=pl.col("err") - pl.col("season").replace_strict(bmap,
                                                              default=0.0))
        return float((corr["e2"]**2).mean())**0.5
    raise ValueError(mode)


def main():
    modes = ["A", "B", "C", "D"]
    names = {"A":"pooled","B":"per-station","C":"per-season","D":"self-split"}
    old = {(v,t): load(v,t) for v in ("wind_u","wind_v")
           for t in ("base","hrrr")}
    print("June Delta-bias-free under each definition (target in [ ]):")
    winner = None
    for m in modes:
        ds = {v: bf(old[(v,"hrrr")], m) - bf(old[(v,"base")], m)
              for v in ("wind_u","wind_v")}
        ok = all(round(ds[v],3)==TARGET[v] for v in ds)
        print(f"  {m} {names[m]:<12} wind_u {ds['wind_u']:+.4f} "
              f"[{TARGET['wind_u']:+.3f}]  wind_v {ds['wind_v']:+.4f} "
              f"[{TARGET['wind_v']:+.3f}]  {'<== MATCH BOTH' if ok else ''}")
        if ok and winner is None:
            winner = m
    if winner is None:
        print("\nNO candidate reproduces both cells: the definition is "
              "something else again (paste this output).")
        return 2
    print(f"\nDefinition identified: {names[winner]} ({winner}). "
          "Applying to corrected-cache parquets:")
    for v in ("wind_u","wind_v"):
        nb = load(v, "base_precipfix"); nh = load(v, "hrrr_precipfix")
        base_r = float((nb["err"]**2).mean())**0.5
        hrrr_r = float((nh["err"]**2).mean())**0.5
        dbf = bf(nh, winner) - bf(nb, winner)
        print(f"  {v}: Base {base_r:.3f} | HRRR {hrrr_r:.3f} | "
              f"Draw {hrrr_r-base_r:+.3f} | Dbias-free {dbf:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
