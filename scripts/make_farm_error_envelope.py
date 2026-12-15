#!/usr/bin/env python3
"""Error envelope of the two-member analysis at one withheld station, by hour of day.

Modeled on Zhang et al. (2025, IEEE TGRS 63, 4701621, their Fig. 6), which shows
for station FARM the range that the MiMa temperature errors fall within (100%,
80%, 50%, 20%) at each step of the forecast hour, with zero error in red. Here
the errors are the Paper A stacked-ensemble analysis minus the observation at a
station held out of the analysis (leave-one-station-out), pooled over every
valid hour of the test year and grouped by hour of day.

Input: outputs/reports/preds_<var>_<Y>-01-01_<Y+1>-01-01_ensemble.parquet,
written by  python scripts/ridge_stacker.py --variable <var> --write
Run from the repo root (seconds, no GPU):
    python scripts/make_farm_error_envelope.py
    python scripts/make_farm_error_envelope.py --outer 99     # 99% in place of the full range
    python scripts/make_farm_error_envelope.py --station BMTN --utc
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
# central ranges of the errors: label -> (lower, upper) percentile
LEVELS = [("100%", 0, 100, "-", 1.3), ("80%", 10, 90, (0, (5, 2)), 1.1),
          ("50%", 25, 75, (0, (1, 1.5)), 1.4), ("20%", 40, 60, (0, (6, 2, 1, 2)), 1.1)]
INK, ZERO = "#1f3b5a", "#c0392b"
UNITS = {"air_temperature": "°C", "dew_point": "°C", "relative_humidity": "%",
         "station_pressure": "hPa", "solar_radiation": "W m$^{-2}$",
         "wind_u": "m s$^{-1}$", "wind_v": "m s$^{-1}$", "precip": "mm"}


def normalize_time_ns(df):
    """Same unit repair as ridge_stacker.py: some parquets store ns integers under a us label."""
    epoch = df.select(pl.col("time").cast(pl.Int64).alias("e"))["e"].drop_nulls()
    mx = abs(int(epoch.max())) if len(epoch) else 0
    scale = (1 if mx > 1e17 else 1_000 if mx > 1e14
             else 1_000_000 if mx > 1e11 else 1_000_000_000)
    return df.with_columns(
        (pl.col("time").cast(pl.Int64) * scale).cast(pl.Datetime("ns")).alias("time"))


def envelope(err, hour, levels=LEVELS):
    hrs = np.arange(24)
    n = np.array([(hour == h).sum() for h in hrs])
    q = {lab: np.array([np.percentile(err[hour == h], [lo, hi]) if n[h] else [np.nan, np.nan]
                        for h in hrs])
         for lab, lo, hi, _, _ in levels}
    return hrs, n, q


def draw(hrs, q, station, year, n_total, unit, utc, levels=LEVELS):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.15, 2.9))
    # light nested fills help the eye find each pair of lines; the lines carry the identity
    for (lab, *_), a in zip(levels[1:], (0.10, 0.10, 0.12)):
        ax.fill_between(hrs, q[lab][:, 0], q[lab][:, 1], color=INK, alpha=a, lw=0, zorder=0)
    ax.axhline(0, color=ZERO, lw=1.5, zorder=1, label="zero error")
    for lab, _, _, ls, lw in levels:
        lo, hi = q[lab][:, 0], q[lab][:, 1]
        ax.plot(hrs, hi, color=INK, ls=ls, lw=lw, zorder=2, label=f"{lab} of errors")
        ax.plot(hrs, lo, color=INK, ls=ls, lw=lw, zorder=2)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day (UTC)" if utc else "Hour of day (LST, UTC − 6 h)")
    ax.set_ylabel(f"Analysis minus\nobservation ({unit})")
    ax.set_title(f"{station}, withheld, {year} (n = {n_total:,} h)", loc="left", fontsize=7.5)
    ax.margins(y=0.04)
    h, l = ax.get_legend_handles_labels()
    order = [1, 2, 3, 4, 0]
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, handlelength=2.4,
              columnspacing=1.2)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default="FARM")
    ap.add_argument("--variable", default="air_temperature")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--utc", action="store_true", help="UTC hours (default: local standard time, UTC-6)")
    ap.add_argument("--outer", type=float, default=100,
                    help="outermost band in percent: 100 is the full range, as in Zhang et al.; 99 drops the worst 1%%")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"figures/{args.station.lower()}_error_envelope_{args.variable}_{args.year}.png")

    p = REPORTS / f"preds_{args.variable}_{args.year}-01-01_{args.year + 1}-01-01_ensemble.parquet"
    if not p.exists():
        sys.exit(f"missing {p.name}. Make it first with:\n"
                 f"  python scripts/ridge_stacker.py --variable {args.variable} --write")
    df = pl.read_parquet(str(p), columns=["station_id", "time", "y_true", "y_pred"])
    df = normalize_time_ns(df).with_columns(pl.col("station_id").cast(pl.Utf8))
    st = df.filter(pl.col("station_id") == args.station).drop_nulls().drop_nans()
    if st.height == 0:
        sys.exit(f"no rows for {args.station}. Stations in the file: "
                 + " ".join(sorted(df["station_id"].unique().to_list())))
    t = st["time"].to_numpy().astype("datetime64[ns]")
    yrs = np.unique(t.astype("datetime64[Y]").astype(int) + 1970)
    assert list(yrs) == [args.year], f"file holds years {yrs}"
    hour = ((t - t.astype("datetime64[D]")) // np.timedelta64(1, "h")).astype(int)
    if not args.utc:
        hour = (hour - 6) % 24
    err = st["y_pred"].to_numpy() - st["y_true"].to_numpy()

    levels = list(LEVELS)
    if args.outer < 100:
        cut = (100 - args.outer) / 2
        levels[0] = (f"{args.outer:g}%", cut, 100 - cut, "-", 1.3)
        out = out.with_name(out.stem + f"_outer{args.outer:g}" + out.suffix)
    hrs, n, q = envelope(err, hour, levels)
    if (n == 0).any():
        sys.exit(f"{args.station} has rows at only {int((n > 0).sum())} of 24 hours of day in {p.name} "
                 f"({err.size} rows). An hour-of-day envelope needs every hour; run "
                 f"scripts/check_pred_hours.py to see which file is short.")
    unit = UNITS.get(args.variable, "")
    bias = err.mean(); rmse = np.sqrt((err ** 2).mean())
    print(f"{args.station} {args.variable} {args.year}: {err.size:,} station-hours, "
          f"{n.min()}-{n.max()} per hour of day")
    print(f"RMSE {rmse:.3f}  bias {bias:+.3f}  bias-free RMSE {np.sqrt(max(rmse**2 - bias**2, 0)):.3f} {unit}")
    print("hour   " + "  ".join(f"{lab:>15s}" for lab, *_ in levels))
    for h in hrs:
        print(f"{h:4d}   " + "  ".join(f"{q[lab][h,0]:+6.2f} to {q[lab][h,1]:+5.2f}" for lab, *_ in levels))

    fig = draw(hrs, q, args.station, args.year, err.size, unit, args.utc, levels)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
