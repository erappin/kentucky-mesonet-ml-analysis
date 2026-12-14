#!/usr/bin/env python3
"""
make_figs_3to6_v2.py  (Paper B Figs. 3 to 6 at print size, 2026-11-30)

Redraws the four multi-panel evaluation figures from the CSVs that
eval_distributions.py already wrote, at the width they print in the manuscript,
so the lettering prints at its stated size (9 pt labels, 8.5 pt tick labels)
instead of the 5 to 7 pt the scaled-down originals reach.

  Fig. 3  rank histograms           rank_histogram_<var>.csv          6.5 in wide
  Fig. 4  spread-skill relations    spread_skill_bins_<var>.csv       5.5 in wide
  Fig. 5  coverage reliability      metrics_summary_<var>.csv         5.5 in wide
  Fig. 6  cost-quality frontier     metrics_summary_<var>.csv         6.5 in wide

Panels (a, b) are the diffusion member for air temperature and station pressure,
(c, d) flow matching with two Euler steps, as in the manuscript captions.
Nothing is recomputed: every plotted number is read from the CSVs.

Before drawing, the script checks that the CSVs are the run the manuscript
reports (Tables 1 and 3: CRPS, spread-skill, raw and calibrated coverage, case
counts) and that each bins file agrees with its summary file. Any mismatch stops
the run with exit 1 and nothing is written.

Run from the repo root (CPU, seconds):
    python scripts/make_figs_3to6_v2.py
Writes figures/fig{3,4,5,6}_*_v2.pdf (vector, for AMS upload) and .png (600 dpi,
for the Word file). The original figures are untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,          # embed TrueType so the PDF text stays editable
}
BLUE, ORANGE = "#33658A", "#F26419"
M = 16                           # ensemble size
VARS = ("air_temperature", "station_pressure")
UNIT = {"air_temperature": "°C", "station_pressure": "hPa"}
NAME = {"air_temperature": "Air temperature", "station_pressure": "Station pressure"}
PANELS = [  # (letter, variable, sampler) in manuscript order
    ("a", "air_temperature", "diffusion"),
    ("b", "station_pressure", "diffusion"),
    ("c", "air_temperature", "flow Euler-2"),
    ("d", "station_pressure", "flow Euler-2"),
]

# Manuscript values the CSVs must reproduce (Table 1 and Table 3, r2).
EXPECT = {
    ("air_temperature", "diffusion"): dict(crps_fair=0.471, spread_skill_ratio=0.61,
                                           cov90_raw_test=0.656, cov90_cqr_test=0.888, n_cases=15341),
    ("station_pressure", "diffusion"): dict(crps_fair=0.948, spread_skill_ratio=0.18,
                                            cov90_raw_test=0.208, cov90_cqr_test=0.923, n_cases=15123),
    ("air_temperature", "flow Euler-2"): dict(crps_fair=0.547, spread_skill_ratio=0.46, cov90_raw_test=0.531),
    ("station_pressure", "flow Euler-2"): dict(crps_fair=0.526, spread_skill_ratio=0.52, cov90_raw_test=0.695),
}
# Fig. 6 sweep: CRPS and raw coverage per configuration (Table 3).
SWEEP = {
    "air_temperature": {"euler2": (0.547, 0.531), "euler4": (0.577, 0.378), "euler8": (0.602, 0.239),
                        "euler16": (0.578, 0.321), "heun16": (0.535, 0.515)},
    "station_pressure": {"euler2": (0.526, 0.695), "euler4": (0.710, 0.558), "euler8": (0.922, 0.330),
                         "euler16": (1.061, 0.071), "heun16": (0.995, 0.238)},
}
# Measured wall costs, s per analysis hour (manuscript section 4e and Table 3).
COST = {"euler2": 18.0, "euler4": 35.0, "euler8": 71.0, "euler16": 143.0,
        "heun16": 286.0, "diffusion": 290.0}
EULER = ["euler2", "euler4", "euler8", "euler16"]
LEVELS = ["50", "80", "90", "95"]

problems: list[str] = []


def check(label, got, want, tol):
    if not (abs(float(got) - want) <= tol):
        problems.append(f"{label}: CSV {float(got):.4f}, manuscript {want}")


def stem(var, sampler):
    return var if sampler == "diffusion" else f"{var}_flow_euler2"


def load(args):
    data = {}
    for _, var, sampler in PANELS:
        d = Path(args.diff_dir if sampler == "diffusion" else args.flow_dir)
        s = stem(var, sampler)
        paths = {k: d / f"{k}_{s}.csv" for k in ("metrics_summary", "rank_histogram", "spread_skill_bins")}
        for p in paths.values():
            if not p.is_file():
                print(f"FATAL: missing {p}", file=sys.stderr)
                sys.exit(1)
        summ = pd.read_csv(paths["metrics_summary"]).iloc[0]
        rank = pd.read_csv(paths["rank_histogram"])
        bins = pd.read_csv(paths["spread_skill_bins"])
        tag = f"{var}, {sampler}"

        # 1) the manuscript's numbers
        for k, want in EXPECT[(var, sampler)].items():
            tol = 0 if k == "n_cases" else (0.006 if k == "spread_skill_ratio" else 0.0011)
            check(f"{tag} {k}", summ[k], want, tol)
        # 2) the rank and bins files belong to the same run as the summary
        n = int(summ["n_cases"])
        if len(rank) != M + 1 or int(rank["count"].sum()) != n:
            problems.append(f"{tag} rank histogram: {len(rank)} ranks, {int(rank['count'].sum())} cases, summary {n}")
        if int(bins["n"].sum()) != n:
            problems.append(f"{tag} spread-skill bins hold {int(bins['n'].sum())} cases, summary {n}")
        w = bins["n"] / bins["n"].sum()
        check(f"{tag} bins mean spread vs summary", (w * bins["mean_spread"]).sum(),
              float(summ["mean_spread_corrected"]), 1e-3 * float(summ["mean_spread_corrected"]))
        check(f"{tag} bins RMSE vs summary", math.sqrt((w * bins["rmse"] ** 2).sum()),
              float(summ["rmse_ens_mean"]), 1e-3 * float(summ["rmse_ens_mean"]))
        data[(var, sampler)] = dict(summary=summ, rank=rank, bins=bins)

    sweep = {}
    for var in VARS:
        rows = {}
        for t in EULER + ["heun16"]:
            p = Path(args.flow_dir) / f"metrics_summary_{var}_flow_{t}.csv"
            if not p.is_file():
                print(f"FATAL: missing {p}", file=sys.stderr)
                sys.exit(1)
            rows[t] = pd.read_csv(p).iloc[0]
            check(f"{var} flow {t} CRPS", rows[t]["crps_fair"], SWEEP[var][t][0], 0.0011)
            check(f"{var} flow {t} raw cov90", rows[t]["cov90_raw_test"], SWEEP[var][t][1], 0.0011)
        rows["diffusion"] = data[(var, "diffusion")]["summary"]
        sweep[var] = rows
    return data, sweep


def panel_title(ax, letter, var, sampler):
    ax.set_title(f"({letter}) {NAME[var]}, {sampler}", loc="left")


def save(fig, out: Path, dpi):
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=dpi)
    w, h = fig.get_size_inches()
    print(f"  wrote {out.with_suffix('.pdf')} and .png  ({w:.2f} x {h:.2f} in, {dpi} dpi)")
    plt.close(fig)


def fig3(data, outdir, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.4), layout="constrained")
    for ax, (letter, var, sampler) in zip(axes.flat, PANELS):
        r = data[(var, sampler)]["rank"]
        ax.bar(r["rank"], r["freq"], width=0.8, color=BLUE, linewidth=0)
        ax.axhline(1.0 / (M + 1), color="k", ls="--", lw=0.9)
        ax.set_xlim(-0.8, M + 0.8)
        ax.xaxis.set_major_locator(FixedLocator([0, 4, 8, 12, 16]))
        ax.set_ylim(0, None)
        panel_title(ax, letter, var, sampler)
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency")
    for ax in axes[1, :]:
        ax.set_xlabel("Rank of observation among 16 members")
    save(fig, outdir / "fig3_rank_histograms_v2", dpi)


def fig4(data, outdir, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.2), layout="constrained")
    for ax, (letter, var, sampler) in zip(axes.flat, PANELS):
        b = data[(var, sampler)]["bins"]
        top = max(b["mean_spread"].max(), b["rmse"].max()) * 1.06
        ax.plot([0, top], [0, top], "k--", lw=0.9)
        ax.plot(b["mean_spread"], b["rmse"], "o-", color=BLUE)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        panel_title(ax, letter, var, sampler)
    for ax, var in zip(axes[1, :], VARS):
        ax.set_xlabel(f"Binned spread ({UNIT[var]})")
    for col, var in enumerate(VARS):
        for ax in axes[:, col]:
            ax.set_ylabel(f"RMSE of ensemble mean ({UNIT[var]})")
    save(fig, outdir / "fig4_spread_skill_v2", dpi)


def fig5(data, outdir, dpi):
    nominal = [int(l) / 100 for l in LEVELS]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 5.2), layout="constrained")
    for ax, (letter, var, sampler) in zip(axes.flat, PANELS):
        s = data[(var, sampler)]["summary"]
        ax.plot([0, 1], [0, 1], "k--", lw=0.9)
        ax.plot(nominal, [s[f"cov{l}_raw_test"] for l in LEVELS], "o-", color=ORANGE, label="Raw ensemble")
        ax.plot(nominal, [s[f"cov{l}_cqr_test"] for l in LEVELS], "s-", color=BLUE,
                label="Additive conformal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        panel_title(ax, letter, var, sampler)
    axes[0, 0].legend(loc="upper left", frameon=False, handlelength=1.6)
    for ax in axes[1, :]:
        ax.set_xlabel("Nominal coverage")
    for ax in axes[:, 0]:
        ax.set_ylabel("Empirical coverage")
    save(fig, outdir / "fig5_coverage_v2", dpi)


def fig6(sweep, outdir, dpi):
    color = {"air_temperature": ORANGE, "station_pressure": BLUE}
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 3.1), layout="constrained")
    for var in VARS:
        rows, c = sweep[var], color[var]
        xs = [COST[t] for t in EULER]
        for ax, key in ((ax_a, "crps_fair"), (ax_b, "cov90_raw_test")):
            ax.plot(xs, [rows[t][key] for t in EULER], "o-", color=c)
            ax.plot(COST["heun16"], rows["heun16"][key], "^", color=c, ms=6.5)
            ax.plot(COST["diffusion"], rows["diffusion"][key], "s", color=c, ms=6.5, mfc="none", mew=1.5)
    for ax, ylab, title in ((ax_a, "CRPS", "(a) Score against cost"),
                            (ax_b, "Raw coverage at nominal 90%", "(b) Dispersion against cost")):
        ax.set_xscale("log")
        ax.set_xlim(14, 380)
        ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Seconds per analysis hour (measured)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.3)
    ax_b.axhline(0.90, color="k", ls="--", lw=0.9)
    ax_b.set_ylim(0, 1)
    handles = [Line2D([], [], color=ORANGE, marker="o", label="Air temperature"),
               Line2D([], [], color=BLUE, marker="o", label="Station pressure"),
               Line2D([], [], color="k", marker="^", ls="", ms=6.5, label="Flow Heun-16"),
               Line2D([], [], color="k", marker="s", ls="", ms=6.5, mfc="none", mew=1.5,
                      label="Diffusion Heun-16")]
    try:  # one row above both panels, clear of every curve (matplotlib >= 3.7)
        fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, handlelength=1.6)
    except ValueError:
        print("  note: matplotlib < 3.7, legend placed inside panel (a)")
        ax_a.legend(handles=handles, loc="upper left", frameon=False, handlelength=1.6)
    save(fig, outdir / "fig6_frontier_v2", dpi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff-dir", default="results_partb/dist_eval_2025only")
    ap.add_argument("--flow-dir", default="results_partb/dist_eval_flow_2025only")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    print("script md5:", hashlib.md5(open(__file__, "rb").read()).hexdigest())

    data, sweep = load(args)
    if problems:
        print("FATAL: the CSVs do not match the manuscript; nothing written.", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        sys.exit(1)
    print("checks passed: Tables 1 and 3 reproduced, bins and rank files agree with their summaries")

    plt.rcParams.update(STYLE)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig3(data, outdir, args.dpi)
    fig4(data, outdir, args.dpi)
    fig5(data, outdir, args.dpi)
    fig6(sweep, outdir, args.dpi)


if __name__ == "__main__":
    main()
