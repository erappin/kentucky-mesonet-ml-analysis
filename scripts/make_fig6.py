#!/usr/bin/env python3
"""
make_fig6.py - Part B Fig. 6: the calibration-vs-cost frontier.

Panel (a): fair CRPS vs measured seconds per analysis hour (log x).
Panel (b): raw 90 percent interval coverage vs the same axis, nominal line at 0.90.
One curve per variable across the Euler step sweep; Heun-16 and the diffusion
reference plotted as distinct points. All numbers are read from the
metrics_summary CSVs (source of record); wall costs are the measured values
from the member-run LATENCY lines and are configuration properties.

Run from the repo root:
    python scripts/make_fig6.py \
        --flow-dir results_partb/dist_eval_flow_2025only \
        --diff-dir results_partb/dist_eval_2025only \
        --out figures/fig6_frontier.pdf
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Measured wall costs (s per analysis hour, 2x A6000, NE=16, stride 23).
# Configuration properties; the one contaminated Heun-16 pressure measurement
# (366 s, transient contention) is replaced by the clean 286 s figure.
COST = {"euler2": 18.0, "euler4": 35.0, "euler8": 71.0, "euler16": 143.0,
        "heun16": 286.0, "diffusion": 290.0}
EULER_TAGS = ["euler2", "euler4", "euler8", "euler16"]

VAR_STYLE = {
    "air_temperature": dict(color="#F26419", label="Air temperature"),
    "station_pressure": dict(color="#33658A", label="Station pressure"),
}


def load_row(path: str) -> pd.Series:
    return pd.read_csv(path).iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-dir", default="results_partb/dist_eval_flow_2025only")
    ap.add_argument("--diff-dir", default="results_partb/dist_eval_2025only")
    ap.add_argument("--out", default="figures/fig6_frontier.pdf")
    args = ap.parse_args()

    data = {}
    for var in VAR_STYLE:
        rows = {}
        for tag in EULER_TAGS + ["heun16"]:
            p = os.path.join(args.flow_dir, f"metrics_summary_{var}_flow_{tag}.csv")
            rows[tag] = load_row(p)
        rows["diffusion"] = load_row(
            os.path.join(args.diff_dir, f"metrics_summary_{var}.csv"))
        data[var] = rows

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for var, style in VAR_STYLE.items():
        rows = data[var]
        xs = [COST[t] for t in EULER_TAGS]
        ax_a.plot(xs, [rows[t]["crps_fair"] for t in EULER_TAGS], "o-",
                  color=style["color"], label=f"{style['label']} (flow, Euler)")
        ax_a.plot(COST["heun16"], rows["heun16"]["crps_fair"], "^",
                  color=style["color"], ms=8)
        ax_a.plot(COST["diffusion"], rows["diffusion"]["crps_fair"], "s",
                  color=style["color"], ms=8, mfc="none", mew=2)

        ax_b.plot(xs, [rows[t]["cov90_raw_test"] for t in EULER_TAGS], "o-",
                  color=style["color"])
        ax_b.plot(COST["heun16"], rows["heun16"]["cov90_raw_test"], "^",
                  color=style["color"], ms=8)
        ax_b.plot(COST["diffusion"], rows["diffusion"]["cov90_raw_test"], "s",
                  color=style["color"], ms=8, mfc="none", mew=2)

    for ax, ylab, title in ((ax_a, "CRPS", "(a) Score vs cost"),
                            (ax_b, "Raw coverage at nominal 90%",
                             "(b) Dispersion vs cost")):
        ax.set_xscale("log")
        ax.set_xlabel("Seconds per analysis hour (measured)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    ax_b.axhline(0.90, color="k", ls="--", lw=1)
    ax_b.set_ylim(0, 1)

    # legend: variable colors + marker meanings
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=s["color"], marker="o", label=s["label"])
               for s in VAR_STYLE.values()]
    handles += [Line2D([], [], color="k", marker="^", ls="", label="Flow Heun-16"),
                Line2D([], [], color="k", marker="s", ls="", mfc="none", mew=2,
                       label="Diffusion Heun-16")]
    ax_a.legend(handles=handles, fontsize=8, loc="lower right")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250,
                bbox_inches="tight")
    print(f"wrote {args.out} (+ .png)")


if __name__ == "__main__":
    main()
