#!/usr/bin/env python3
"""
make_fig8.py - Part B Fig. 8: the solar A/B monthly delta series with the
satellite-arm bias trace: the three regimes (GOES-16 skill, transition shock,
mature GOES-19 recovery), read from Table 5's monthly rows (source of record).

Run from the repo root:
    python scripts/make_fig8.py --table results_partb/solar_ab/table5.csv \
        --out figures/fig8_solar_ab.pdf
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SEAM_X = 3 + 3.5 / 30.0     # 2025-04-04 in month coordinates (0-indexed months)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results_partb/solar_ab/table5.csv")
    ap.add_argument("--out", default="figures/fig8_solar_ab.pdf")
    args = ap.parse_args()

    t = pd.read_csv(args.table)
    m = t[t["stratum"].astype(str).str.match(r"^2025-\d\d$")].copy()
    if m.empty:
        raise SystemExit("no monthly rows in the table; rerun make_table5.py "
                         "(md5 6c222ba...) which adds them")
    m = m.sort_values("stratum").reset_index(drop=True)
    x = range(len(m))
    labels = [s[-2:] for s in m["stratum"]]

    fig, ax1 = plt.subplots(figsize=(8.6, 3.6))
    colors = ["#33658A" if v < 0 else "#C44536" for v in m["delta_bf_pct"]]
    ax1.bar(x, m["delta_bf_pct"], color=colors, width=0.7)
    ax1.axhline(0, color="k", lw=0.8)
    ax1.axvline(SEAM_X, color="k", ls="--", lw=1)
    ax1.annotate("GOES-16 \u2192 GOES-19\n(4 Apr)", xy=(SEAM_X, ax1.get_ylim()[1]),
                 xytext=(SEAM_X + 0.15, max(m["delta_bf_pct"]) * 0.9),
                 fontsize=8, va="top")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Month of 2025")
    ax1.set_ylabel("Bias-free RMSE change (%)\nsatellite minus baseline")
    ax1.set_title("Solar A/B: monthly benefit of the COD-derived channels",
                  fontsize=10)

    ax2 = ax1.twinx()
    ax2.plot(x, m["bias_goes"], "o-", color="#F26419", ms=4, lw=1.4,
             label="satellite-arm mean bias")
    ax2.set_ylabel("Satellite-arm mean bias (W m$^{-2}$)", color="#F26419")
    ax2.tick_params(axis="y", labelcolor="#F26419")
    ax2.axhline(0, color="#F26419", lw=0.5, alpha=0.4)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250,
                bbox_inches="tight")
    print(f"wrote {args.out} (+ .png)")


if __name__ == "__main__":
    main()
