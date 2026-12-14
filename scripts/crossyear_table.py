#!/usr/bin/env python
"""
crossyear_table.py
==================

Merge the per-year aggregate summary CSVs (written by manuscript_figures.py
--mode year) into ONE cross-year comparison table, per variable and method,
with 2024 and 2025 side by side and their year-to-year differences. This is the
table that supports a "the ML-minus-baseline bias structure is stable across
years" statement in the manuscript.

Input : outputs/manuscript_figures/aggregate_summary_2024_s<stride>.csv
        outputs/manuscript_figures/aggregate_summary_2025_s<stride>.csv
        (each: variable, method, family, hours, domain_mean_diff,
         domain_mean_spread, domain_mean_rmse, unit)

Output: outputs/manuscript_figures/crossyear_comparison_s<stride>.csv
          one row per (variable, method): the mean/spread/RMSE for each year
          plus deltas (2025 minus 2024) and the absolute mean-diff change.
        outputs/manuscript_figures/crossyear_comparison_s<stride>.txt
          the same, human-readable, grouped by variable, for quick reading.

The mean difference (ML minus baseline) is the bias term; if it is close between
the two years, the systematic offset the ensemble removes is stable. |delta mean|
is therefore the key stability number and the table is sorted to surface the
largest year-to-year mean-diff changes first within each variable.

Run:
  python scripts/crossyear_table.py --stride 1
  python scripts/crossyear_table.py --stride 1 --years 2024 2025
"""

from __future__ import annotations
import argparse, csv, logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "manuscript_figures"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("crossyear")

METHOD_ORDER = ["hrrr", "idw", "linear", "linear_rbf", "tps_rbf", "kriging"]
VAR_ORDER = ["air_temperature", "dew_point", "station_pressure", "solar_radiation",
             "wind_u", "wind_v", "precip"]
FAMILY = {"hrrr": "HRRR", "idw": "obs", "linear": "obs",
          "linear_rbf": "obs", "tps_rbf": "obs", "kriging": "obs"}


def read_summary(path):
    """Return {(variable, method): dict of floats + unit}."""
    rows = {}
    if not path.exists():
        log.warning("missing %s", path)
        return rows
    with open(path) as fh:
        r = csv.DictReader(fh)
        for d in r:
            key = (d["variable"], d["method"])
            # Prefer the Kentucky-masked statistics when present. The analysis crop is
            # a rectangular slice of a rotated Lambert grid and extends well outside the
            # state; all 86 stations are inside Kentucky, so full-crop means are driven
            # by the obs interpolators EXTRAPOLATING over the buffer. The paper's claims
            # rest on the masked values; full-crop is kept for comparison.
            def _pick(ky_key, full_key):
                v = d.get(ky_key, "")
                try:
                    f = float(v)
                    if f == f:          # not NaN
                        return f, True
                except (TypeError, ValueError):
                    pass
                return float(d[full_key]), False
            mean, used_ky = _pick("ky_mean_diff", "domain_mean_diff")
            spread, _ = _pick("ky_mean_spread", "domain_mean_spread")
            rmse, _ = _pick("ky_mean_rmse", "domain_mean_rmse")
            rows[key] = {
                "family": d.get("family", FAMILY.get(d["method"], "?")),
                "hours": int(float(d.get("hours", 0))),
                "mean": mean, "spread": spread, "rmse": rmse,
                "full_mean": float(d["domain_mean_diff"]),
                "full_rmse": float(d["domain_mean_rmse"]),
                "ky": used_ky,
                "unit": d.get("unit", ""),
            }
    return rows


def _vkey(var):
    return (VAR_ORDER.index(var) if var in VAR_ORDER else len(VAR_ORDER), var)


def _mkey(m):
    return (METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER), m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--years", nargs=2, type=int, default=[2024, 2025],
                    help="two years, earlier first")
    ap.add_argument("--dir", default=str(OUT_DIR))
    args = ap.parse_args()
    y0, y1 = args.years
    d = Path(args.dir)
    s0 = read_summary(d / f"aggregate_summary_{y0}_s{args.stride}.csv")
    s1 = read_summary(d / f"aggregate_summary_{y1}_s{args.stride}.csv")
    if not s0 or not s1:
        log.error("need both years' summaries; have %d rows for %d and %d rows for %d",
                  len(s0), y0, len(s1), y1)
        if not s0 and not s1:
            return

    keys = sorted(set(s0) | set(s1), key=lambda k: (_vkey(k[0]), _mkey(k[1])))
    csv_path = d / f"crossyear_comparison_s{args.stride}.csv"
    txt_path = d / f"crossyear_comparison_s{args.stride}.txt"

    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "variable", "method", "family", "unit",
            f"mean_{y0}", f"mean_{y1}", "mean_delta", "abs_mean_delta",
            f"spread_{y0}", f"spread_{y1}", "spread_delta",
            f"rmse_{y0}", f"rmse_{y1}", "rmse_delta",
            f"hours_{y0}", f"hours_{y1}",
        ])
        for var, m in keys:
            a = s0.get((var, m)); b = s1.get((var, m))
            unit = (a or b)["unit"]; fam = (a or b)["family"]
            def g(rec, k): return rec[k] if rec else float("nan")
            m0, m1 = g(a, "mean"), g(b, "mean")
            sp0, sp1 = g(a, "spread"), g(b, "spread")
            r0, r1 = g(a, "rmse"), g(b, "rmse")
            md = (m1 - m0) if (a and b) else float("nan")
            w.writerow([
                var, m, fam, unit,
                f"{m0:.4f}", f"{m1:.4f}", f"{md:.4f}", f"{abs(md):.4f}",
                f"{sp0:.4f}", f"{sp1:.4f}", f"{(sp1-sp0):.4f}" if (a and b) else "",
                f"{r0:.4f}", f"{r1:.4f}", f"{(r1-r0):.4f}" if (a and b) else "",
                g(a, "hours") if a else "", g(b, "hours") if b else "",
            ])
    log.info("wrote %s", csv_path)

    # human-readable, grouped by variable, sorted by |mean delta| within variable
    lines = []
    anyky = any(r.get("ky") for r in list(s0.values()) + list(s1.values()))
    scope = ("Kentucky-masked (statistics over the state only, excluding the "
             "out-of-state buffer where the observation interpolators extrapolate)"
             if anyky else "FULL CROP -- includes the out-of-state buffer; "
             "obs-interpolator values there are extrapolation, not skill")
    lines.append(f"Cross-year comparison of ML-minus-baseline aggregates  "
                 f"({y0} vs {y1}, stride {args.stride})")
    lines.append(f"Scope: {scope}")
    lines.append("mean = domain-mean difference (bias term); a small mean_delta means "
                 "the systematic offset the ensemble removes is stable across years.")
    lines.append("")
    header = (f"{'method':13s} {'fam':4s} {'mean '+str(y0):>11s} {'mean '+str(y1):>11s} "
              f"{'d.mean':>9s} {'rmse '+str(y0):>11s} {'rmse '+str(y1):>11s} {'unit':>7s}")
    by_var = {}
    for var, m in keys:
        by_var.setdefault(var, []).append(m)
    for var in sorted(by_var, key=_vkey):
        lines.append(f"=== {var} ===")
        lines.append(header)
        # sort methods within the variable by |mean delta| desc to surface drift
        def mdelta(m):
            a = s0.get((var, m)); b = s1.get((var, m))
            return abs(b["mean"] - a["mean"]) if (a and b) else -1
        for m in sorted(by_var[var], key=lambda mm: (-mdelta(mm), _mkey(mm))):
            a = s0.get((var, m)); b = s1.get((var, m))
            unit = (a or b)["unit"]; fam = (a or b)["family"]
            m0 = a["mean"] if a else float("nan"); m1 = b["mean"] if b else float("nan")
            r0 = a["rmse"] if a else float("nan"); r1 = b["rmse"] if b else float("nan")
            dm = (m1 - m0) if (a and b) else float("nan")
            lines.append(f"{m:13s} {fam:4s} {m0:>11.4f} {m1:>11.4f} {dm:>+9.4f} "
                         f"{r0:>11.4f} {r1:>11.4f} {unit:>7s}")
        lines.append("")
    # overall stability summary: max |mean delta| across all rows
    both = [(var, m) for (var, m) in keys if s0.get((var, m)) and s1.get((var, m))]
    if both:
        drifts = [(abs(s1[(v, m)]["mean"] - s0[(v, m)]["mean"]), v, m) for (v, m) in both]
        drifts.sort(reverse=True)
        lines.append("Largest year-to-year mean-difference changes (top 5):")
        for dd, v, m in drifts[:5]:
            unit = s0[(v, m)]["unit"]
            lines.append(f"  {v} / {m}: |delta mean| = {dd:.4f} {unit}")
        med = sorted(x[0] for x in drifts)[len(drifts)//2]
        lines.append(f"median |delta mean| across {len(drifts)} (variable, method) pairs: {med:.4f}")
    txt_path.write_text("\n".join(lines) + "\n")
    log.info("wrote %s", txt_path)
    print("wrote", csv_path, "and", txt_path)


if __name__ == "__main__":
    main()
