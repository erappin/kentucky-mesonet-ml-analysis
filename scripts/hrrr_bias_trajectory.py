#!/usr/bin/env python
"""Render the multi-year HRRR-vs-station bias trajectory (2021-2025).

Consumes the per-year hrrrbias_<var>_<year>.json files written by
hrrr_station_bias.py and reports, per variable: the annual bias trajectory, the
PER-SEASON trajectory across years, and a stability summary (annual drift range,
monotone vs wandering, and whether the seasonal swing itself is stable). This is
the model-free evidence that HRRR's bias relative to the Mesonet drifts
interannually -- the mechanism behind the model's output-bias drift and the
justification for reporting bias-free RMSE as primary.

Optionally writes Figure 1 (per-season trajectory, one panel per variable) with
--figure.

Usage:
  python scripts/hrrr_bias_trajectory.py
  python scripts/hrrr_bias_trajectory.py --figure outputs/figs/fig1_hrrr_bias.png
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
DEFAULT_VARS = ["air_temperature", "dew_point", "station_pressure", "wind_u", "wind_v"]
DEFAULT_YEARS = [2021, 2022, 2023, 2024, 2025]
ORDER = ["DJF", "MAM", "JJA", "SON"]
UNIT = {"air_temperature": "C", "dew_point": "C", "station_pressure": "hPa",
        "wind_u": "m/s", "wind_v": "m/s"}


def load(v, y):
    p = REPORT_DIR / f"hrrrbias_{v}_{y}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vars", nargs="*", default=DEFAULT_VARS)
    ap.add_argument("--years", nargs="*", type=int, default=DEFAULT_YEARS)
    ap.add_argument("--figure", default=None, help="path to write the per-season figure")
    ap.add_argument("--wind-ylim", type=float, default=0.3,
                    help="shared symmetric y-limit (m/s) for the wind_u and wind_v panels; "
                         "widened automatically if the data exceed it; <=0 disables")
    args = ap.parse_args()

    print("\nDIRECT HRRR-vs-STATION BIAS TRAJECTORY  (model-free; HRRR field minus obs)")
    print("=" * 74)
    print("All years on equal footing (no model, no training contamination).\n")

    for v in args.vars:
        recs = {y: load(v, y) for y in args.years}
        present = [y for y in args.years if recs[y]]
        if not present:
            print(f"### {v}: no hrrrbias_*.json found -- run the sweep first\n"); continue
        u = UNIT.get(v, "")
        print(f"### {v}  ({u})")
        ann = [recs[y]["overall_bias"] if recs[y] else None for y in args.years]
        print("  annual: " + "  ".join(f"{y}:{b:+.3f}" if b is not None else f"{y}:--"
                                        for y, b in zip(args.years, ann)))
        pv = [b for b in ann if b is not None]
        if len(pv) >= 2:
            steps = [pv[i+1]-pv[i] for i in range(len(pv)-1)]
            mono = all(s > 0 for s in steps) or all(s < 0 for s in steps)
            print(f"  annual range {max(pv)-min(pv):.3f}; "
                  f"{'MONOTONE drift' if mono else 'wandering'}; "
                  f"steps {', '.join(f'{s:+.3f}' for s in steps)}")
        # per-season trajectory
        print(f"  {'season':6s} " + " ".join(f"{y:>8d}" for y in args.years) + "   range")
        for s in ORDER:
            vals = [recs[y]["by_season"].get(s) if recs[y] else None for y in args.years]
            sv = [x for x in vals if x is not None]
            rg = (max(sv)-min(sv)) if len(sv) >= 2 else float("nan")
            print(f"  {s:6s} " + " ".join(f"{x:+8.3f}" if x is not None else "      --"
                                          for x in vals) + f"   {rg:.3f}")
        # seasonal swing stability
        swings = []
        for y in args.years:
            if recs[y]:
                bs = [recs[y]["by_season"][s] for s in ORDER]
                swings.append(max(bs)-min(bs))
        if swings:
            import statistics
            mean_sw = statistics.fmean(swings)
            tag = "STABLE" if (max(swings)-min(swings)) < 0.3*max(mean_sw, 1e-9) else "VARIES"
            print(f"  seasonal swing per year: {', '.join(f'{s:.2f}' for s in swings)} "
                  f"(mean {mean_sw:.2f}, {tag} across years)")
            print(f"  -> \"HRRR's {v.replace('_',' ')} bias shows a persistent seasonal "
                  f"swing of ~{mean_sw:.1f} {u} each year; the annual mean "
                  f"{'drifts' if len(pv)>=2 and (max(pv)-min(pv))>0.1 else 'is near-steady'} "
                  f"across 2021-2025.\"")
        print()

    if args.figure:
        _figure(args.vars, args.years, Path(args.figure), wind_ylim=args.wind_ylim)


def _figure(vars_, years, out, wind_ylim=0.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"air_temperature": "Air temperature", "dew_point": "Dew point",
              "station_pressure": "Station pressure", "wind_u": "Wind u", "wind_v": "Wind v"}
    units = {"air_temperature": "$\\degree$C", "dew_point": "$\\degree$C",
             "station_pressure": "hPa", "wind_u": "m s$^{-1}$", "wind_v": "m s$^{-1}$"}
    colors = {"DJF": "#2b6cb0", "MAM": "#38a169", "JJA": "#c53030", "SON": "#b7791f"}
    n = len(vars_); cols = 3; rows = (n + cols) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.3*cols, 3.7*rows)); axes = axes.ravel()
    # Reviewer request: the u and v panels share one symmetric y-scale so the two
    # components can be read against each other. Default +/-0.3 m/s; widened only
    # if any plotted value (seasonal or annual) would be clipped.
    wind_vars = [v for v in vars_ if v in ("wind_u", "wind_v")]
    if wind_ylim and wind_ylim > 0 and wind_vars:
        peak = max(abs(load(v, y)["by_season"][s]) for v in wind_vars for y in years for s in ORDER)
        peak = max(peak, max(abs(load(v, y)["overall_bias"]) for v in wind_vars for y in years))
        wlim = max(wind_ylim, 1.05 * peak)
    else:
        wlim = None
    for ax, v in zip(axes, vars_):
        for s in ORDER:
            vals = [load(v, y)["by_season"][s] for y in years]
            ax.plot(years, vals, marker="o", ms=4, lw=1.6, color=colors[s], label=s)
        ann = [load(v, y)["overall_bias"] for y in years]
        ax.plot(years, ann, marker="s", ms=5, lw=2.2, color="black", ls="--", label="annual", zorder=5)
        ax.axhline(0, color="#888", lw=0.8, ls=":")
        ax.set_title(labels.get(v, v), fontsize=11, fontweight="bold")
        ax.set_ylabel(f"HRRR \u2212 obs ({units.get(v,'')})", fontsize=9)
        ax.set_xticks(years); ax.tick_params(labelsize=8); ax.grid(alpha=0.25)
        if wlim is not None and v in ("wind_u", "wind_v"):
            ax.set_ylim(-wlim, wlim)
    for ax in axes[len(vars_):]:
        ax.axis("off")
        h, l = axes[0].get_legend_handles_labels()
        ax.legend(h, l, loc="center", fontsize=12, title="Season", title_fontsize=12, frameon=False)
    fig.suptitle("Direct HRRR-minus-station bias by season, "
                 f"{years[0]}\u2013{years[-1]} (model-free)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote figure -> {out}")


if __name__ == "__main__":
    main()
