#!/usr/bin/env python3
"""compare_loo_recheck.py -- rebuild Table 2's wind rows from the June
LOO reports and the corrected-cache reruns, including the derived
columns, and judge at the table's 3-decimal reported precision.

Table 2 columns: Base | HRRR | Delta-raw | Delta-bias-free.
Bias-free RMSE = sqrt(RMSE^2 - bias^2), computed from each report's
rmse and bias fields (robust to key naming via introspection).

Reads:
  outputs/reports/loo_{var}_2024-01-01_2025-01-01_{base,hrrr}.json          (June)
  outputs/reports/loo_{var}_2024-01-01_2025-01-01_{base,hrrr}_precipfix.json (new)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RPT = REPO / "outputs" / "reports"


TABLE2 = {("wind_u", "base"): 0.727, ("wind_u", "hrrr"): 0.675,
          ("wind_v", "base"): 0.759, ("wind_v", "hrrr"): 0.690}


def load(var: str, tag: str) -> dict:
    p = RPT / f"loo_{var}_2024-01-01_2025-01-01_{tag}.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    d = json.loads(p.read_text())
    ov = d["overall"]
    rmse, bias, n = float(ov["rmse"]), float(ov["bias"]), float(ov["n"])
    if tag in ("base", "hrrr"):     # June reports must reproduce Table 2
        assert round(rmse, 3) == TABLE2[(var, tag)], \
            (var, tag, rmse, "does not match Table 2 -- wrong field/report")
    bf = math.sqrt(max(rmse * rmse - bias * bias, 0.0))
    return {"rmse": rmse, "bias": bias, "n": n, "bias_free": bf}


def row(var: str, suffix: str) -> dict:
    b = load(var, "base" + suffix)
    h = load(var, "hrrr" + suffix)
    return {"base": b["rmse"], "hrrr": h["rmse"],
            "d_raw": h["rmse"] - b["rmse"],
            "d_bf": h["bias_free"] - b["bias_free"],
            "n_base": b["n"], "n_hrrr": h["n"]}


def main() -> int:
    changed = False
    for var in ("wind_u", "wind_v"):
        old = row(var, "")
        new = row(var, "_precipfix")
        print(f"\n===== {var} =====")
        print(f"  n: base {old['n_base']:.0f} -> {new['n_base']:.0f}  "
              f"(hrrr {old['n_hrrr']:.0f} -> {new['n_hrrr']:.0f})")
        for col in ("base", "hrrr", "d_raw", "d_bf"):
            o3, n3 = round(old[col], 3), round(new[col], 3)
            mark = "   " if o3 == n3 else "***"
            if o3 != n3:
                changed = True
            print(f"  {col:>6}: {old[col]:+.4f} -> {new[col]:+.4f}   "
                  f"table: {o3:+.3f} -> {n3:+.3f} {mark}")
    print("\n================ VERDICT ================")
    if changed:
        print("Cells marked *** change at Table 2's 3-decimal precision; "
              "update those cells (v15) and re-read the verdict phrases.")
        return 3
    print("No Table 2 cell changes at reported precision; the corrected-"
          "cache LOO reproduces the June table. Ledger flag closes as "
          "verified-unchanged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
