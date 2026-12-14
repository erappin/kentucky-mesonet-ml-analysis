#!/usr/bin/env python
"""
plot_method_differences.py
==========================

Document 2: one PDF page per variable, with four difference panels \u2014 the ML
analysis MINUS each interpolation method:

    ML \u2212 bilinear,  ML \u2212 nearest,  ML \u2212 cubic,  ML \u2212 optimal_interpolation

Read directly from the CSVs written by make_interp_csvs.py. A shared, symmetric
diverging color scale (centered on zero) is used across the four panels of a
variable, so red means the ML analysis is higher than the interpolated field and
blue means lower, on the same scale for all four methods.

HONEST HANDLING OF MISSING ML FIELDS
------------------------------------
The ML analysis CSV currently carries real values only for precipitation; the
other-variable ML analyses are not yet produced. For any variable whose ML
column is empty, the ML \u2212 method difference is undefined, and this script
annotates the page "ML analysis field not yet produced \u2014 difference undefined"
rather than plotting zeros or fabricated values. Precipitation is the variable
for which this document is meaningful today; the rest become meaningful once the
corresponding analysis fields exist.

For the non-precip variables, the four classical CSVs share an identical
precipitation column (the ML precip), so differencing precipitation across
methods for the *precipitation* row reflects only the MRMS-regridding differences
where relevant; see the companion Document 1 for the fields themselves.

Run (server):
  python scripts/plot_method_differences.py --time '2025-05-08T21'
  python scripts/plot_method_differences.py --time '2025-05-08T21' --stride 4
"""

from __future__ import annotations
import argparse, glob, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("plot_diffs")

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k):
        return None

CSV_DIR = ROOT / "outputs" / "interp_csvs"
OUT_DIR = ROOT / "outputs" / "interp_figs"

INTERP = ["bilinear","nearest","cubic","optimal_interpolation"]
INTERP_LABEL = {"bilinear":"ML \u2212 Bilinear","nearest":"ML \u2212 Nearest-neighbor",
                "cubic":"ML \u2212 Cubic spline","optimal_interpolation":"ML \u2212 Optimal interpolation"}
VARS = [
    ("temperature","Air temperature","\u00b0C"),
    ("dew_point","Dew point","\u00b0C"),
    ("station_pressure","Station pressure","hPa"),
    ("solar_radiation","Solar radiation","W m\u207b\u00b2"),
    ("wind_speed","Wind speed","m s\u207b\u00b9"),
    ("precipitation","Precipitation","mm"),
]


def load(time_tag, method):
    matches = sorted(glob.glob(str(CSV_DIR / f"interp_{method}_*{time_tag}*.csv")))
    if not matches:
        matches = sorted(glob.glob(str(CSV_DIR / f"interp_{method}_*.csv")))
    if not matches:
        return None
    return np.genfromtxt(matches[-1], delimiter=",", names=True, dtype=None, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--point-size", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    tag = args.time.replace(":","")
    ml = load(tag, "ml_analysis")
    if ml is None:
        log.error("ml_analysis CSV not found; cannot form differences"); sys.exit(2)
    interp = {m: load(tag, m) for m in INTERP}
    st = args.stride

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = Path(args.out) if args.out else OUT_DIR / f"method_differences_{tag}.pdf"

    with PdfPages(out_pdf) as pdf:
        for col, pretty, units in VARS:
            ml_has = col in ml.dtype.names and np.isfinite(ml[col][::st]).any()
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle(f"{pretty} ({units}) \u2014 ML minus each interpolation \u2014 {args.time}",
                         fontsize=13, fontweight="bold", y=0.98)

            if not ml_has:
                fig.text(0.5, 0.5,
                         f"ML analysis field for {pretty.lower()} not yet produced \u2014 difference undefined.\n"
                         f"(The ML analysis CSV currently carries real values only for precipitation.)",
                         ha="center", va="center", fontsize=13, color="#a33",
                         bbox=dict(boxstyle="round", fc="#fdf0f0", ec="#a33"))
                pdf.savefig(fig, dpi=120); plt.close(fig)
                log.info("page (no ML data): %s", pretty); continue

            mlv = ml[col][::st]; lon = ml["longitude"][::st]; lat = ml["latitude"][::st]

            # compute all four diffs first for a shared symmetric scale
            diffs = {}
            for m in INTERP:
                a = interp.get(m)
                if a is None or col not in a.dtype.names: diffs[m] = None; continue
                d = mlv - a[col][::st]
                diffs[m] = d
            alld = np.concatenate([d[np.isfinite(d)] for d in diffs.values() if d is not None])
            if alld.size == 0:
                fig.text(0.5,0.5,"no interpolation data to difference", ha="center", va="center")
                pdf.savefig(fig, dpi=120); plt.close(fig); continue
            lim = float(np.nanpercentile(np.abs(alld), 99))
            lim = max(lim, 1e-6)

            sc = None
            for i, m in enumerate(INTERP):
                ax = fig.add_subplot(2, 2, i+1)
                d = diffs[m]
                if d is None:
                    ax.text(0.5,0.5,"no data",ha="center",va="center",transform=ax.transAxes,color="#888")
                    ax.set_title(INTERP_LABEL[m], fontsize=10); ax.set_xticks([]); ax.set_yticks([]); continue
                good = np.isfinite(d)
                sc = ax.scatter(lon[good], lat[good], c=d[good], s=args.point_size,
                                cmap="RdBu_r", vmin=-lim, vmax=lim, linewidths=0, marker="s")
                draw_ky(ax, color="0.15", lw=0.7)          # Kentucky reference outline
                mean_d = float(np.nanmean(d[good])); rms_d = float(np.sqrt(np.nanmean(d[good]**2)))
                ax.set_title(f"{INTERP_LABEL[m]}   (mean {mean_d:+.2f}, rms {rms_d:.2f} {units})", fontsize=9)
                ax.set_xlabel("lon", fontsize=8); ax.set_ylabel("lat", fontsize=8)
                ax.tick_params(labelsize=7); ax.set_aspect("equal", adjustable="box")
            if sc is not None:
                cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
                cb = fig.colorbar(sc, cax=cbar_ax)
                cb.set_label(f"ML \u2212 method ({units})", fontsize=10)
            # manual spacing (tight_layout can't handle the manually placed colorbar axis)
            fig.subplots_adjust(left=0.06, right=0.88, top=0.90, bottom=0.08, wspace=0.18, hspace=0.22)
            pdf.savefig(fig, dpi=140); plt.close(fig)
            log.info("page done: %s", pretty)

        d = pdf.infodict(); d["Title"] = f"ML-minus-method differences {args.time}"

    log.info("wrote %s", out_pdf)
    print("wrote", out_pdf)


if __name__ == "__main__":
    main()
