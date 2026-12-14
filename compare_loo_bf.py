#!/usr/bin/env python3
"""compare_loo_bf.py -- final Table 2 verdict using the project's
standard per-station bias removal, computed from dumped prediction
parquets (station, truth, pred, ... rows).

Definitions:
  err            = pred - truth
  bias_s         = mean(err) within station s
  bias-free RMSE = sqrt( mean over all rows of (err - bias_{s(row)})^2 )
                 = sqrt( sum_s n_s (rmse_s^2 - bias_s^2) / N )
  (pooled overall RMSE/bias also printed as cross-check)

Parquet discovery: for each (var, tag) it globs outputs/** for
parquets whose names contain the variable and the tag ('precipfix'
for new; June files lack it). If June parquets are absent it says so
and proceeds with new-only values (definition then rests on whichever
reproduces Table 2 if June IS found; otherwise flagged).
"""

from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
TABLE2_BF_DELTA = {"wind_u": -0.056, "wind_v": -0.068}
TABLE2_RMSE = {("wind_u","base"):0.727, ("wind_u","hrrr"):0.675,
               ("wind_v","base"):0.759, ("wind_v","hrrr"):0.690}


def find_parquet(var: str, tag: str, new: bool) -> Path | None:
    hits = []
    for pat in [f"outputs/**/*{var}*{tag}*.parquet",
                f"outputs/**/*{var}*pred*.parquet"]:
        for h in glob.glob(str(REPO / pat), recursive=True):
            name = Path(h).name.lower()
            if var not in name or tag not in name:
                continue
            if new != ("precipfix" in name):
                continue
            if "member" in name or "flow" in name:   # Part B artifacts
                continue
            hits.append(Path(h))
    hits = sorted(set(hits))
    if len(hits) > 1:
        print(f"  note: {len(hits)} candidates for {var}/{tag} new={new}; "
              f"using {hits[-1].name}")
    return hits[-1] if hits else None


def stats(p: Path) -> dict:
    df = pl.read_parquet(p)
    cols = {c.lower(): c for c in df.columns}
    tru = cols.get("truth") or cols.get("obs") or cols.get("y")
    prd = cols.get("pred") or cols.get("prediction") or cols.get("yhat")
    sid = cols.get("station") or cols.get("station_id") or cols.get("sid")
    assert tru and prd and sid, f"columns unrecognized in {p.name}: {df.columns}"
    df = df.with_columns(err=pl.col(prd) - pl.col(tru)).drop_nulls("err")
    n = len(df)
    pooled_bias = float(df["err"].mean())
    pooled_rmse = float((df["err"] ** 2).mean()) ** 0.5
    per = (df.group_by(sid)
             .agg(ns=pl.len(), b=pl.col("err").mean(),
                  m2=(pl.col("err") ** 2).mean()))
    bf2 = float(((per["m2"] - per["b"] ** 2) * per["ns"]).sum() / n)
    return {"n": n, "rmse": pooled_rmse, "bias": pooled_bias,
            "bf": math.sqrt(max(bf2, 0.0))}


def main() -> int:
    changed = False
    for var in ("wind_u", "wind_v"):
        print(f"\n===== {var} =====")
        vals = {}
        for tag in ("base", "hrrr"):
            for new in (False, True):
                p = find_parquet(var, tag, new)
                key = (tag, "new" if new else "old")
                if p is None:
                    print(f"  {key}: parquet NOT FOUND")
                    vals[key] = None
                    continue
                vals[key] = stats(p)
                v = vals[key]
                print(f"  {key} ({p.name}): n={v['n']}  rmse={v['rmse']:.4f}"
                      f"  bias={v['bias']:+.4f}  bf={v['bf']:.4f}")
        # parity proofs where June exists
        june_ok = all(vals.get((t, "old")) for t in ("base", "hrrr"))
        if june_ok:
            d_bf_old = vals[("hrrr","old")]["bf"] - vals[("base","old")]["bf"]
            print(f"  June per-station d_bf = {d_bf_old:+.4f} "
                  f"(Table 2: {TABLE2_BF_DELTA[var]:+.3f}) "
                  f"{'MATCH' if round(d_bf_old,3)==TABLE2_BF_DELTA[var] else 'MISMATCH'}")
            for t in ("base", "hrrr"):
                assert round(vals[(t,"old")]["rmse"],3)==TABLE2_RMSE[(var,t)], \
                    (var, t, vals[(t,"old")]["rmse"])
        else:
            print("  (June parquets missing: definition parity unproven; "
                  "new values computed under per-station definition)")
        if not all(vals.get((t,"new")) for t in ("base","hrrr")):
            print("  NEW parquets missing -- rerun with --dump-predictions "
                  "did not produce them; check the eval script's dump path.")
            return 2
        nb, nh = vals[("base","new")], vals[("hrrr","new")]
        d_raw_new = nh["rmse"] - nb["rmse"]
        d_bf_new = nh["bf"] - nb["bf"]
        print(f"  NEW table row: base {nb['rmse']:.3f}  hrrr {nh['rmse']:.3f}"
              f"  d_raw {d_raw_new:+.3f}  d_bf {d_bf_new:+.3f}")
        old_cells = [TABLE2_RMSE[(var,'base')], TABLE2_RMSE[(var,'hrrr')],
                     None, TABLE2_BF_DELTA[var]]
        new_cells = [round(nb['rmse'],3), round(nh['rmse'],3),
                     round(d_raw_new,3), round(d_bf_new,3)]
        if (new_cells[0], new_cells[1], new_cells[3]) != \
           (old_cells[0], old_cells[1], old_cells[3]):
            changed = True
    print("\n================ VERDICT ================")
    print("CELLS CHANGE -> v15" if changed else "Table 2 reproduced; no edits")
    return 3 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
