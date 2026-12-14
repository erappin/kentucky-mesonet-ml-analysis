#!/usr/bin/env python3
"""export_gap_taxonomy.py -- the measured 2021-2025 Kentucky Mesonet gap
taxonomy as a manuscript statistic.

Reads the versioned gap-filled cache and writes four artifacts to
data/processed/taxonomy/:

  gap_taxonomy_full.csv        41-row long table: variable, class, n,
                               percent of that variable's record,
                               n filled, fill fraction
  gap_taxonomy_manuscript.csv  pivot: one row per variable, columns
                               Observed % | A/B/C/D (n and filled %)
                               plus an all-variables TOTAL row
  gap_taxonomy_table.tex       booktabs LaTeX version of the pivot
  gap_taxonomy_table.txt       aligned plain-text version for pasting
  gap_taxonomy_table.pdf       vector PDF rendering of the pivot

Run (read-only, seconds):
    python scripts/export_gap_taxonomy.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "data" / "processed" / "stations_gapfilled_v1_20260731.parquet"
OUT = REPO / "data" / "processed" / "taxonomy"

LABELS = {0: "observed", 1: "A (<=1 h)", 2: "B (1-24 h)",
          3: "C (>24 h)", 4: "D (sensor-specific)"}
PRETTY = {"P_sta": "station pressure", "RH": "relative humidity",
          "T": "air temperature", "Td": "dew point",
          "precip": "precipitation", "swdn": "shortwave radiation",
          "wd10": "wind direction", "wgust": "wind gust",
          "ws10": "wind speed"}
EXPECTED_ROWS = 30_722_679



def _fmt_pdf(v):
    if isinstance(v, float):
        return "--" if v != v else f"{v:.1f}"
    return f"{v:,}"


def write_pdf(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col_labels = ["Variable", "Obs.\n(%)",
                  "A\nn", "A\nfill %", "B\nn", "B\nfill %",
                  "C\nn", "C\nfill %", "D\nn", "D\nfill %"]
    cells = []
    for row in rows:
        line = [row["Variable"], f'{row["Observed (%)"]:.1f}']
        for tag in "ABCD":
            line += [_fmt_pdf(row[f"{tag} n"]),
                     _fmt_pdf(row[f"{tag} filled (%)"])]
        cells.append(line)

    fig, ax = plt.subplots(figsize=(10.5, 0.42 * (len(cells) + 3)))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=col_labels,
                   cellLoc="right", loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    tab.scale(1.0, 1.55)
    ncols = len(col_labels)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("none")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.visible_edges = "B"
            cell.set_edgecolor("black")
            cell.set_linewidth(1.2)
        if c == 0:
            cell.get_text().set_ha("left")
        if r == len(cells):                     # total row
            cell.visible_edges = "T"
            cell.set_edgecolor("black")
            cell.set_linewidth(0.8)
            cell.set_text_props(weight="bold")
    for r in range(len(cells) + 1):
        tab[r, 0].set_width(0.17)
        for c in range(1, ncols):
            tab[r, c].set_width((1 - 0.17) / (ncols - 1))
    ax.set_title("Gap taxonomy of the 2021\u20132025 Kentucky Mesonet "
                 "record (86 stations, hourly)\n"
                 "A: gaps \u2264 1 h;  B: 1\u201324 h;  C: > 24 h;  "
                 "D: sensor-specific (\u2265 half of other variables valid)",
                 fontsize=10, pad=14)
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(SRC, columns=["variable", "gap_type",
                                       "value_filled", "imp_flag"])
    assert len(df) == EXPECTED_ROWS, f"row count {len(df)} != {EXPECTED_ROWS}"

    # ---------------- long table ----------------
    long = (df.group_by(["variable", "gap_type"])
              .agg(n=pl.len(),
                   n_filled=pl.col("value_filled").is_finite().sum())
              .sort(["variable", "gap_type"]))
    totals = long.group_by("variable").agg(tot=pl.col("n").sum())
    long = (long.join(totals, on="variable")
                .with_columns(
                    pct_of_record=(100 * pl.col("n") / pl.col("tot")),
                    fill_frac=(pl.col("n_filled") / pl.col("n")),
                    label=pl.col("gap_type").replace_strict(LABELS))
                .drop("tot"))
    long.write_csv(OUT / "gap_taxonomy_full.csv", float_precision=4)
    print(f"wrote gap_taxonomy_full.csv ({len(long)} rows)")

    # ---------------- pivot for the manuscript ----------------
    rows = []
    for var in sorted(PRETTY):
        sub = {r["gap_type"]: r for r in
               long.filter(pl.col("variable") == var).iter_rows(named=True)}
        tot = sum(r["n"] for r in sub.values())
        row = {"Variable": PRETTY[var],
               "Observed (%)": 100 * sub.get(0, {"n": 0})["n"] / tot}
        for g, tag in [(1, "A"), (2, "B"), (3, "C"), (4, "D")]:
            r = sub.get(g)
            row[f"{tag} n"] = r["n"] if r else 0
            row[f"{tag} filled (%)"] = (100 * r["n_filled"] / r["n"]
                                        if r and r["n"] else float("nan"))
        rows.append(row)
    # all-variables total
    tot_row = {"Variable": "all variables"}
    alln = long["n"].sum()
    tot_row["Observed (%)"] = float(
        100 * long.filter(pl.col("gap_type") == 0)["n"].sum() / alln)
    for g, tag in [(1, "A"), (2, "B"), (3, "C"), (4, "D")]:
        sub = long.filter(pl.col("gap_type") == g)
        n, nf = int(sub["n"].sum()), int(sub["n_filled"].sum())
        tot_row[f"{tag} n"] = n
        tot_row[f"{tag} filled (%)"] = 100 * nf / n if n else float("nan")
    rows.append(tot_row)

    piv = pl.DataFrame(rows)
    piv.write_csv(OUT / "gap_taxonomy_manuscript.csv", float_precision=1)
    print("wrote gap_taxonomy_manuscript.csv")

    # ---------------- LaTeX ----------------
    def fmt(v, pct=False):
        if isinstance(v, float):
            return "--" if v != v else f"{v:.1f}"
        return f"{v:,}"
    with open(OUT / "gap_taxonomy_table.tex", "w") as f:
        f.write("\\begin{table}[t]\n\\caption{Gap taxonomy of the "
                "2021--2025 Kentucky Mesonet record (86 stations, hourly). "
                "For each class: number of samples and percentage filled. "
                "Type A: gaps of at most 1 h; B: 1--24 h; C: longer than "
                "24 h; D: sensor-specific outages with at least half of "
                "the station's other variables valid.}\n"
                "\\label{tab:gap_taxonomy}\n\\centering\n"
                "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
                " & Obs. & \\multicolumn{2}{c}{A} & \\multicolumn{2}{c}{B}"
                " & \\multicolumn{2}{c}{C} & \\multicolumn{2}{c}{D}\\\\\n"
                "Variable & (\\%) & $n$ & fill & $n$ & fill & $n$ & fill"
                " & $n$ & fill\\\\\n\\midrule\n")
        for row in rows:
            cells = [row["Variable"], f'{row["Observed (%)"]:.1f}']
            for tag in "ABCD":
                cells += [fmt(row[f"{tag} n"]),
                          fmt(row[f"{tag} filled (%)"], pct=True)]
            sep = "\\midrule\n" if row["Variable"] == "all variables" else ""
            f.write(sep + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print("wrote gap_taxonomy_table.tex")

    # ---------------- plain text ----------------
    hdr = (f'{"Variable":<20}{"Obs%":>7}'
           + "".join(f'{t+" n":>10}{"fill%":>7}' for t in "ABCD"))
    with open(OUT / "gap_taxonomy_table.txt", "w") as f:
        f.write(hdr + "\n" + "-" * len(hdr) + "\n")
        for row in rows:
            line = f'{row["Variable"]:<20}{row["Observed (%)"]:>7.1f}'
            for tag in "ABCD":
                fp = row[f"{tag} filled (%)"]
                line += (f'{row[f"{tag} n"]:>10,}'
                         + (f'{fp:>7.1f}' if fp == fp else f'{"--":>7}'))
            f.write(line + "\n")
    print("wrote gap_taxonomy_table.txt")
    write_pdf(rows, OUT / "gap_taxonomy_table.pdf")
    print("wrote gap_taxonomy_table.pdf")
    print(open(OUT / "gap_taxonomy_table.txt").read())


if __name__ == "__main__":
    main()
