#!/usr/bin/env python3
"""Spread-skill ratio in the standard form (Fortin et al. 2014) for every Table 3 configuration. Read-only.

Run from ~/mesonet_interpolation:  python scripts/spread_skill_rms.py 2>&1 | tee outputs/logs/spread_skill_rms.log

Finds every <prefix><variable>_<year>_members_rank*.parquet under outputs/ (long format: station, valid_time,
member, value, obs), and for each ensemble computes
  new ratio  = sqrt(mean member variance (n-1) x (M+1)/M) / raw RMSE of the ensemble mean   (Fortin et al. 2014)
  old ratio  = mean member standard deviation x sqrt((M+1)/M) / raw RMSE                    (r8 manuscript)
  fair CRPS  (Ferro 2014), to identify each file set with its Table 3 row and settle the Heun-16 rounding.
Gates (exit 1 on failure): the diffusion and two-step Euler sets must reproduce the interval logs (new ratio
0.673 / 0.210 / 0.474 / 0.547, fair CRPS 0.471 / 0.948 / 0.547 / 0.526, cases 15,341 / 15,123) and the old
ratio must reproduce the manuscript's 0.61 / 0.18 / 0.46 / 0.52. Writes results_partb/spread_skill_rms.csv.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VARS = ("air_temperature", "station_pressure")
# Table 3 of r8: fair CRPS and cases per configuration, used to name each file set (tolerance 0.0015)
TABLE3 = {
    "air_temperature": {"Diffusion Heun-16": 0.471, "Flow Euler-2": 0.547, "Flow Euler-4": 0.577,
                        "Flow Euler-8": 0.602, "Flow Euler-16": 0.578, "Flow Heun-16": 0.535},
    "station_pressure": {"Diffusion Heun-16": 0.948, "Flow Euler-2": 0.526, "Flow Euler-4": 0.710,
                         "Flow Euler-8": 0.922, "Flow Euler-16": 1.061, "Flow Heun-16": 0.995},
}
CASES = {"air_temperature": 15341, "station_pressure": 15123}
# values already established (interval logs and r8), checked before anything is printed for the other rows
GATE = {
    ("air_temperature", "Diffusion Heun-16"): {"new": 0.673, "old": 0.61},
    ("air_temperature", "Flow Euler-2"): {"new": 0.474, "old": 0.46},
    ("station_pressure", "Diffusion Heun-16"): {"new": 0.210, "old": 0.18},
    ("station_pressure", "Flow Euler-2"): {"new": 0.547, "old": 0.52},
}
PAT = re.compile(r"^(?P<prefix>.*?)(?P<var>" + "|".join(VARS) + r")_(?P<year>\d{4})_members_rank\d+\.parquet$")


def load(files):
    d = pd.concat([pd.read_parquet(f, columns=["station", "valid_time", "member", "value", "obs"]) for f in files])
    d = d.drop_duplicates(subset=["station", "valid_time", "member"], keep="last")
    d = d.sort_values(["station", "valid_time", "member"])
    ne = d["member"].nunique()
    sizes = d.groupby(["station", "valid_time"]).size()
    if (sizes != ne).any():
        raise SystemExit(f"FATAL: {int((sizes != ne).sum())} station-hours lack some of the {ne} members")
    X = d["value"].to_numpy(float).reshape(-1, ne)
    O = d["obs"].to_numpy(float).reshape(-1, ne)
    keep = np.isfinite(O[:, 0])
    return X[keep], O[keep, 0], ne


def scores(X, y, ne):
    mean = X.mean(axis=1)
    rmse = math.sqrt(float(np.mean((mean - y) ** 2)))
    var1 = X.var(axis=1, ddof=1)
    k = math.sqrt((ne + 1) / ne)
    xs = np.sort(X, axis=1)
    w = 2 * np.arange(1, ne + 1) - ne - 1
    fair = np.mean(np.abs(X - y[:, None]), axis=1) - (xs @ w) / (ne * (ne - 1))
    return {"cases": len(y), "members": ne, "rmse_raw": rmse,
            "ss_new": math.sqrt(float(var1.mean())) * k / rmse,
            "ss_old_ddof1": float(np.sqrt(var1).mean()) * k / rmse,
            "ss_old_ddof0": float(X.std(axis=1, ddof=0).mean()) * k / rmse,
            "crps_fair": float(fair.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="outputs", help="searched recursively for member files")
    ap.add_argument("--year", default="2025")
    ap.add_argument("--out", default="results_partb/spread_skill_rms.csv")
    ap.add_argument("--expect-json", help="testing only: replace TABLE3/CASES/GATE")
    a = ap.parse_args()
    global TABLE3, CASES, GATE
    if a.expect_json:
        e = json.loads(Path(a.expect_json).read_text())
        TABLE3, CASES = e["TABLE3"], e["CASES"]
        GATE = {tuple(k.split("|")): v for k, v in e["GATE"].items()}

    groups = {}
    for f in sorted(Path(a.root).rglob(f"*_{a.year}_members_rank*.parquet")):
        m = PAT.match(f.name)
        if m:
            groups.setdefault((str(f.parent), m["prefix"], m["var"]), []).append(f)
    if not groups:
        raise SystemExit(f"FATAL: no *_{a.year}_members_rank*.parquet under {a.root}")
    print(f"{len(groups)} ensemble file sets under {a.root}/")

    rows = []
    for (folder, prefix, var), files in sorted(groups.items()):
        X, y, ne = load(files)
        s = scores(X, y, ne)
        match = [cfg for cfg, c in TABLE3[var].items() if abs(s["crps_fair"] - c) <= 0.0015]
        cfg = match[0] if len(match) == 1 else ("AMBIGUOUS: " + ", ".join(match) if match else "no Table 3 match")
        rows.append({"folder": folder, "prefix": prefix or "(none)", "variable": var, "config": cfg,
                     "files": len(files), **s})
        print(f"  {folder}/{prefix}{var}: {len(files)} files, {s['cases']:,} cases x {ne} members, "
              f"fair CRPS {s['crps_fair']:.4f} -> {cfg}")
    df = pd.DataFrame(rows)

    fails = []
    for (var, cfg), exp in GATE.items():
        hit = df[(df.variable == var) & (df.config == cfg)]
        if len(hit) != 1:
            fails.append(f"{var} {cfg}: {len(hit)} matching file sets")
            continue
        r = hit.iloc[0]
        if r["cases"] != CASES[var]:
            fails.append(f"{var} {cfg}: {r['cases']} cases, expected {CASES[var]}")
        if abs(r["ss_new"] - exp["new"]) > 0.0015:
            fails.append(f"{var} {cfg}: new ratio {r['ss_new']:.4f}, logs {exp['new']}")
        if min(abs(r["ss_old_ddof1"] - exp["old"]), abs(r["ss_old_ddof0"] - exp["old"])) > 0.006:
            fails.append(f"{var} {cfg}: old ratio {r['ss_old_ddof1']:.4f}/{r['ss_old_ddof0']:.4f}, "
                         f"manuscript {exp['old']}")
    print("\n== gate: diffusion and two-step Euler against the logs and the manuscript ==")
    if fails:
        for f in fails:
            print("  FAIL", f)
        raise SystemExit("STOPPED: gate failed; nothing printed for the other rows, nothing written")
    print("  ok")

    print("\n== Table 3 spread-skill, standard form (old form and fair CRPS for reference) ==")
    print(f"  {'variable':17s} {'configuration':18s} {'new':>6s} {'cell':>5s} {'old (n-1)':>9s} {'old (n)':>8s} "
          f"{'fair CRPS':>10s} {'cases':>7s}")
    order = list(TABLE3["air_temperature"])
    for var in VARS:
        for cfg in order:
            hit = df[(df.variable == var) & (df.config == cfg)]
            if len(hit) != 1:
                print(f"  {var:17s} {cfg:18s}  MISSING ({len(hit)} file sets)")
                continue
            r = hit.iloc[0]
            print(f"  {var:17s} {cfg:18s} {r['ss_new']:6.3f} {r['ss_new']:5.2f} {r['ss_old_ddof1']:9.3f} "
                  f"{r['ss_old_ddof0']:8.3f} {r['crps_fair']:10.4f} {int(r['cases']):7,d}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
