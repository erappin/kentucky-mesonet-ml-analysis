#!/usr/bin/env python3
"""render_gap_taxonomy_pdf.py -- typeset the gap-taxonomy table as a
vector PDF, from the CSV written by export_gap_taxonomy.py.

Run after the export:
    python scripts/export_gap_taxonomy.py
    python scripts/render_gap_taxonomy_pdf.py

Output: data/processed/taxonomy/gap_taxonomy_table.pdf
Style: rule-based (top/mid/bottom rules, no vertical lines), grouped
A/B/C/D column pairs, thousands separators, en-dash for empty cells.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

REPO = Path(__file__).resolve().parents[1]
TAX = REPO / "data" / "processed" / "taxonomy"
CSV = TAX / "gap_taxonomy_manuscript.csv"

CAPTION = ("Gap taxonomy of the 2021\u20132025 Kentucky Mesonet record "
           "(86 stations, hourly). For each class, the number of samples "
           "and the percentage filled. Type A: gaps of at most 1 h; "
           "B: 1\u201324 h; C: longer than 24 h; D: sensor-specific outages "
           "with at least half of the station's other variables valid.")


def main() -> None:
    df = pl.read_csv(CSV)
    n_rows = len(df)

    headers = ["Variable", "Obs.\n(%)"]
    for t in "ABCD":
        headers += [f"{t}\nn", f"{t}\nfill (%)"]

    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):
            return "\u2013"
        if isinstance(v, float):
            return f"{v:.1f}"
        return f"{v:,}"

    cells = []
    for row in df.iter_rows(named=True):
        line = [row["Variable"], fmt(row["Observed (%)"])]
        for t in "ABCD":
            line += [fmt(row[f"{t} n"]), fmt(row[f"{t} filled (%)"])]
        cells.append(line)

    ncol = len(headers)
    fig_w = 9.2
    fig_h = 0.42 * (n_rows + 2) + 1.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    widths = [0.19, 0.07] + [0.105, 0.08] * 4
    tbl = ax.table(cellText=cells, colLabels=headers,
                   colWidths=widths, cellLoc="right", loc="upper center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.55)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0)
        if c == 0:
            cell.set_text_props(ha="left")
        if r == 0:
            cell.set_text_props(weight="bold", ha="right" if c else "left")
            cell.set_linewidth(0)
        # booktabs-style rules via cell edges
    # draw rules manually: top, below header, above total, bottom
    def rule(row_idx, lw):
        for c in range(ncol):
            cell = tbl[row_idx, c]
            cell.visible_edges = "T"
            cell.set_linewidth(lw)
    rule(0, 1.2)                    # toprule (above header)
    rule(1, 0.8)                    # midrule (below header)
    rule(n_rows, 0.6)               # above the all-variables total row
    for c in range(ncol):           # bottomrule
        cell = tbl[n_rows, c]
        cell.visible_edges = "TB"
        cell.set_linewidth(0.6)

    # total row bold
    for c in range(ncol):
        tbl[n_rows, c].set_text_props(weight="bold",
                                      ha="right" if c else "left")

    fig.text(0.06, 0.045, "Table X. " + CAPTION, ha="left", va="bottom",
             fontsize=8.5, wrap=True)
    out = TAX / "gap_taxonomy_table.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
