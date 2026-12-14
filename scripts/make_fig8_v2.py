#!/usr/bin/env python3
"""make_fig8_v2.py: Paper B Fig. 8 redrawn for the corrected GOES-19 run (rule MN). Run from the repo root:

    python scripts/make_fig8_v2.py

(a) Monthly change in bias-free RMSE from the COD-derived channels (satellite arm minus baseline, %),
    with the 3-day block-bootstrap 95% intervals; dashed line at the archive's switch to GOES-19.
(b) Mean bias of each arm by month (W m-2).

Two stacked panels on one month axis replace v1's twin y-axes. 6.5 x 4.3 in, 9 pt labels and 8.5 pt
ticks at print size, vector PDF plus 600 dpi PNG. Reads Table 5 (results_partb/solar_ab/table5.csv) and
the bootstrap file (results_partb/open_items/table5_fullprec_bootstrap.csv) and stops without drawing if
their monthly rows disagree.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SAT, BASE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated: CVD dE 26.6)
INK, GRID = "#191919", "#dcdcdc"
HANDOFF_X = 3 - 0.5 + (3 + 15 / 24) / 30  # 1500 UTC 4 April on a month axis whose bars sit at 0..11
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def die(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="results_partb/solar_ab/table5.csv")
    ap.add_argument("--boot", default="results_partb/open_items/table5_fullprec_bootstrap.csv")
    ap.add_argument("--out", default="figures/fig8_solar_ab_v2")
    a = ap.parse_args()
    t = pd.read_csv(a.table).set_index("stratum")
    b = pd.read_csv(a.boot).set_index("stratum")
    miss = [m for m in MONTHS if m not in t.index or m not in b.index]
    if miss:
        die(f"monthly rows missing: {miss}")
    t, b = t.loc[MONTHS], b.loc[MONTHS]
    bad = []
    for m in MONTHS:
        if int(t.at[m, "n"]) != int(b.at[m, "n"]):
            bad.append(f"{m} n {t.at[m, 'n']} vs {b.at[m, 'n']}")
        for tc, bc in (("delta_bf_pct", "delta_pct"), ("bias_goes", "bias_goes"), ("bias_base", "bias_base")):
            if abs(float(t.at[m, tc]) - float(b.at[m, bc])) > 0.006:
                bad.append(f"{m} {tc} {t.at[m, tc]} vs {b.at[m, bc]}")
    if bad:
        die("Table 5 and the bootstrap file disagree (different runs?):\n  " + "\n  ".join(bad))
    print("GATE: Table 5 and the bootstrap file agree on all 12 months")

    d = b["delta_pct"].to_numpy()
    lo, hi = b["delta_lo"].to_numpy(), b["delta_hi"].to_numpy()
    print(f"{'month':8s}{'delta%':>8s}{'95% interval':>18s}{'bias base':>11s}{'bias sat':>10s}")
    for i, m in enumerate(MONTHS):
        print(f"{m:8s}{d[i]:8.2f}{'[' + f'{lo[i]:.2f}, {hi[i]:.2f}' + ']':>18s}"
              f"{b.at[m, 'bias_base']:11.2f}{b.at[m, 'bias_goes']:10.2f}")

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "legend.fontsize": 8.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.3), sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.13, right=0.985, top=0.975, bottom=0.11, hspace=0.12)
    x = np.arange(12)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(HANDOFF_X, color=INK, ls="--", lw=0.9)
        ax.axhline(0, color=INK, lw=0.8)

    ax1.bar(x, d, width=0.6, color=SAT, edgecolor="white", linewidth=1.0)
    ax1.errorbar(x, d, yerr=[d - lo, hi - d], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    ax1.set_ylabel("Change in bias-free\nRMSE (%)")
    top = max(0.0, float(np.max(hi))) + 3.0           # headroom above zero for the labels
    ax1.set_ylim(min(float(np.min(lo)) - 1.0, -1.0), top)
    ax1.text(HANDOFF_X + 0.08, 0.97, "GOES-19 from 1500 UTC 4 Apr", transform=ax1.get_xaxis_transform(),
             ha="left", va="top", fontsize=8.5)
    ax1.text(0.005, 0.97, "(a)", transform=ax1.transAxes, ha="left", va="top", fontweight="bold")

    ax2.plot(x, b["bias_base"].to_numpy(), "-o", color=BASE, ms=4, lw=1.6, mec="white", mew=0.8,
             label="Baseline arm")
    ax2.plot(x, b["bias_goes"].to_numpy(), "-s", color=SAT, ms=4, lw=1.6, mec="white", mew=0.8,
             label="Satellite arm")
    ax2.set_ylabel("Mean bias (W m$^{-2}$)")
    ax2.legend(loc="upper right", frameon=False, ncol=2, handlelength=1.8)
    lo2 = min(float(b["bias_base"].min()), float(b["bias_goes"].min()))
    hi2 = max(float(b["bias_base"].max()), float(b["bias_goes"].max()))
    ax2.set_ylim(lo2 - 1.0, hi2 + 3.0)
    ax2.text(0.005, 0.97, "(b)", transform=ax2.transAxes, ha="left", va="top", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(LABELS)
    ax2.set_xlim(-0.6, 11.6)
    ax2.set_xlabel("Month of 2025")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))                 # exactly 6.5 x 4.3 in: prints at its own size
    fig.savefig(out.with_suffix(".png"), dpi=600)
    print(f"wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')} (matplotlib {matplotlib.__version__})")


if __name__ == "__main__":
    main()
