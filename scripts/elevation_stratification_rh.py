#!/usr/bin/env python
"""
elevation_stratification_rh.py
==============================

Regenerate Figure 3's elevation-stratification panel with the variable set changed:
DROP precipitation, ADD relative humidity. Everything else matches the version that
produced the current Figure 3 (same metric, same three bins, same bias-free RMSE
definition, same base-vs-hrrr percent change), so the new panel is directly
comparable to the existing one.

Why the change makes sense:
  - Precipitation is a poor fit for this panel. It is spatially discontinuous, the
    leave-station-out RMSE is dominated by hit/miss timing rather than terrain, and
    its bias-free RMSE barely moves with elevation (the previous run showed changes
    under a few percent in every bin). It carries little of the terrain-skill story
    the panel is meant to tell.
  - Relative humidity is one of the information-poor, terrain-influenced variables
    the manuscript argues the HRRR covariates help most. It belongs here alongside
    temperature, dew point, and the winds.

Input parquets (from evaluate_leave_station_out.py --dump-predictions), on the server:
  outputs/reports/preds_{variable}_{start}_{end}_{tag}.parquet
with per-prediction rows (station_id, y_true, y_pred, elev_m, time). For each
variable it loads the BASE and HRRR tags, computes per-station RMSE for each (raw
and drift-invariant bias-free RMSE = RMSE after removing each station's mean error),
bins stations by elevation, aggregates within bin, and reports:

  pct change = 100 * (rmse_hrrr - rmse_base) / rmse_base      (negative favors HRRR)

Output: elevation_stratification_2024.csv (overwrites, now with RH not precip) and
fig3_elevation_stratification_2024.pdf.

Run --inspect first to confirm the RH parquet is present and its schema matches.

  python scripts/elevation_stratification_rh.py --inspect
  python scripts/elevation_stratification_rh.py --year 2024
"""

from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("elev_strat_rh")

REPORTS = ROOT / "outputs" / "reports"
OUT_DIR = ROOT / "outputs" / "manuscript_figures"

# Three elevation bins (m), unchanged from the current Figure 3: only 3 of the 80
# LSO stations exceed 450 m (1 with a pressure sensor), so the higher-terrain cut is
# at 350 m, which pools 8 stations into the top bin.
DEFAULT_EDGES = [0, 200, 350, 1400]
MIN_BIN_N = 8   # warn if any bin has fewer stations than this

# THE VARIABLE-SET CHANGE: precip dropped, relative_humidity added. Order places RH
# next to the other information-poor / terrain-influenced fields.
DEFAULT_VARIABLES = ["air_temperature", "dew_point", "relative_humidity",
                     "station_pressure", "solar_radiation", "wind_u", "wind_v"]

ALIASES = {
    "obs":  ["truth", "obs", "observation", "observed", "y_true", "station_value"],
    "pred": ["pred", "prediction", "predicted", "analysis", "y_pred", "estimate"],
    "elev": ["elev", "elevation", "elev_m", "elevation_m", "z", "height"],
    "station": ["station", "station_id", "sid", "site", "stid", "name"],
    "time": ["time", "valid_time", "datetime", "hour", "timestamp"],
}
UNITS = {"air_temperature": "\u00b0C", "dew_point": "\u00b0C", "station_pressure": "hPa",
         "solar_radiation": "W m\u207b\u00b2", "wind_u": "m s\u207b\u00b9", "wind_v": "m s\u207b\u00b9",
         "relative_humidity": "%"}


def year_range(year):
    return f"{year}-01-01", f"{year+1}-01-01"


def parquet_path(var, year, tag):
    s, e = year_range(year)
    return REPORTS / f"preds_{var}_{s}_{e}_{tag}.parquet"


def pick(cols, kind, override):
    if override:
        if override not in cols:
            raise SystemExit(f"--{kind}-col '{override}' not in {list(cols)}")
        return override
    low = {c.lower(): c for c in cols}
    for a in ALIASES[kind]:
        if a in low:
            return low[a]
    return None


def per_station_rmse(df, obs_c, pred_c, station_c, min_n=24):
    """{station: (raw_rmse, biasfree_rmse, n)}."""
    out = {}
    for sid, g in df.groupby(station_c):
        e = g[pred_c].to_numpy(float) - g[obs_c].to_numpy(float)
        e = e[np.isfinite(e)]
        if e.size < min_n:
            continue
        raw = float(np.sqrt(np.mean(e**2)))
        bf = float(np.sqrt(np.mean((e - e.mean())**2)))
        out[sid] = (raw, bf, e.size)
    return out


def station_elev(df, station_c, elev_c):
    return {sid: float(np.nanmean(g[elev_c].to_numpy(float)))
            for sid, g in df.groupby(station_c)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--base-tag", default="base")
    ap.add_argument("--hrrr-tag", default="hrrr")
    ap.add_argument("--variables", nargs="+", default=DEFAULT_VARIABLES)
    ap.add_argument("--edges", type=float, nargs="+", default=DEFAULT_EDGES)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--obs-col", default=None); ap.add_argument("--pred-col", default=None)
    ap.add_argument("--elev-col", default=None); ap.add_argument("--station-col", default=None)
    ap.add_argument("--min-samples", type=int, default=24)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    import pandas as pd

    if args.inspect:
        # prefer the RH parquet for inspection, since that is the new one
        order = (["relative_humidity"] +
                 [v for v in args.variables if v != "relative_humidity"])
        for v in order:
            for tag in (args.base_tag, args.hrrr_tag):
                p = parquet_path(v, args.year, tag)
                if p.exists():
                    d = pd.read_parquet(p)
                    print(f"\n=== {p.name} ===")
                    print("columns:", list(d.columns)); print("rows:", len(d))
                    oc = pick(d.columns, "obs", None); pc = pick(d.columns, "pred", None)
                    ec = pick(d.columns, "elev", None); sc = pick(d.columns, "station", None)
                    print(f"detected -> obs={oc} pred={pc} elev={ec} station={sc}")
                    if sc: print("n stations:", d[sc].nunique())
                    if ec: print("elev range:", float(d[ec].min()), "-", float(d[ec].max()))
                    with pd.option_context("display.max_columns", None, "display.width", 200):
                        print(d.head(5))
                    return
        raise SystemExit("no parquets found to inspect for those variables/year "
                         "(is preds_relative_humidity_*_base.parquet present?)")

    if "precip" in args.variables:
        log.warning("precip is in the variable list; this regeneration is meant to DROP it")
    if "relative_humidity" not in args.variables:
        log.warning("relative_humidity is NOT in the variable list; this regeneration is "
                    "meant to ADD it")

    edges = np.array(args.edges, float); nb = len(edges) - 1
    binlab = [f"{int(edges[i])}\u2013{int(edges[i+1])} m" for i in range(nb)]
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    import csv as _csv
    rows_out = []
    present = []

    for v in args.variables:
        pb = parquet_path(v, args.year, args.base_tag)
        ph = parquet_path(v, args.year, args.hrrr_tag)
        if not pb.exists() or not ph.exists():
            log.warning("%s: missing %s or %s", v,
                        pb.name if not pb.exists() else "",
                        ph.name if not ph.exists() else "")
            continue
        db = pd.read_parquet(pb); dh = pd.read_parquet(ph)
        obs_c = pick(db.columns, "obs", args.obs_col)
        pred_c = pick(db.columns, "pred", args.pred_col)
        elev_c = pick(db.columns, "elev", args.elev_col)
        station_c = pick(db.columns, "station", args.station_col)
        if None in (obs_c, pred_c, elev_c, station_c):
            log.warning("%s: could not detect columns (obs=%s pred=%s elev=%s station=%s); "
                        "run --inspect", v, obs_c, pred_c, elev_c, station_c)
            continue
        rb = per_station_rmse(db, obs_c, pred_c, station_c, args.min_samples)
        rh = per_station_rmse(dh, obs_c, pred_c, station_c, args.min_samples)
        elev = station_elev(db, station_c, elev_c)
        common = sorted(set(rb) & set(rh))
        if not common:
            log.warning("%s: no stations in both base and hrrr", v); continue
        present.append(v)
        for b in range(nb):
            lo, hi = edges[b], edges[b + 1]
            base_raw, base_bf, hrrr_raw, hrrr_bf = [], [], [], []
            for sid in common:
                z = elev.get(sid, np.nan)
                if np.isfinite(z) and lo <= z < hi:
                    base_raw.append(rb[sid][0]); base_bf.append(rb[sid][1])
                    hrrr_raw.append(rh[sid][0]); hrrr_bf.append(rh[sid][1])
            if not base_raw:
                continue
            Braw = float(np.sqrt(np.mean(np.square(base_raw))))
            Bbf = float(np.sqrt(np.mean(np.square(base_bf))))
            Hraw = float(np.sqrt(np.mean(np.square(hrrr_raw))))
            Hbf = float(np.sqrt(np.mean(np.square(hrrr_bf))))
            pct_raw = 100.0 * (Hraw - Braw) / Braw if Braw > 0 else np.nan
            pct_bf = 100.0 * (Hbf - Bbf) / Bbf if Bbf > 0 else np.nan
            rows_out.append((v, binlab[b], lo, hi, len(base_raw),
                             pct_raw, pct_bf, Bbf, Hbf, UNITS.get(v, "")))
            flag = "  [!] thin bin" if len(base_raw) < MIN_BIN_N else ""
            log.info("  %-18s %-10s n=%2d  bias-free RMSE base %.3f -> hrrr %.3f  (%+.1f%%)%s",
                     v, binlab[b], len(base_raw), Bbf, Hbf, pct_bf, flag)

    if not rows_out:
        raise SystemExit("no per-bin results; run --inspect to check columns and tags")

    csv_path = outdir / f"elevation_stratification_{args.year}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["variable", "elev_bin", "elev_lo_m", "elev_hi_m", "n_stations",
                    "pct_change_raw", "pct_change_biasfree",
                    "biasfree_rmse_base", "biasfree_rmse_hrrr", "unit"])
        for r in rows_out:
            w.writerow([r[0], r[1], r[2], r[3], r[4],
                        f"{r[5]:.2f}", f"{r[6]:.2f}", f"{r[7]:.4f}", f"{r[8]:.4f}", r[9]])
    log.info("wrote %s", csv_path)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vs = present
    ncol = min(3, len(vs)); nrow = int(np.ceil(len(vs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.2 * nrow), squeeze=False)
    for k, v in enumerate(vs):
        ax = axes[k // ncol][k % ncol]
        bl = [r for r in rows_out if r[0] == v]
        labs = [r[1] for r in bl]; pct = [r[6] for r in bl]; ns = [r[4] for r in bl]
        x = np.arange(len(labs))
        colors = ["#2c7bb6" if p <= 0 else "#d7191c" for p in pct]
        ax.bar(x, pct, color=colors)
        ax.axhline(0, color="k", lw=0.8)
        for xi, (p, n) in enumerate(zip(pct, ns)):
            ax.text(xi, p, f"n={n}", ha="center",
                    va="bottom" if p >= 0 else "top", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(labs, rotation=40, ha="right", fontsize=7)
        title = "relative_humidity" if v == "relative_humidity" else v
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("bias-free RMSE change (%)", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    for k in range(len(vs), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"Leave-station-out HRRR-covariate skill by elevation bin, {args.year}\n"
                 f"(bias-free RMSE change vs the station-and-terrain base; negative favors HRRR)",
                 fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = outdir / f"fig3_elevation_stratification_{args.year}.pdf"
    fig.savefig(fig_path, dpi=150); plt.close(fig)
    log.info("wrote %s", fig_path)
    print("wrote", csv_path, "and", fig_path)
    if "relative_humidity" in present:
        print("relative_humidity IS in the output; precip is", 
              "ABSENT (correct)" if "precip" not in present else "still present (check --variables)")
    else:
        print("WARNING: relative_humidity not in output - check that its parquets exist")


if __name__ == "__main__":
    main()
