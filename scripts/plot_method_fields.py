#!/usr/bin/env python
"""
plot_method_fields.py
=====================

Document 1: one PDF page per variable, with five map panels on the page \u2014 one
for each method (bilinear, nearest, cubic, optimal_interpolation, ml_analysis).
Each panel is a scatter/pcolor of that method's field for the chosen hour, read
directly from the CSVs written by make_interp_csvs.py.

Variables (one page each):
  temperature, dew_point, station_pressure, solar_radiation, wind_speed,
  precipitation, mrms_precipitation

For precipitation the five panels show each method's `precipitation` column; for
mrms_precipitation they show each method's `mrms_precipitation` column (which is
MRMS regridded by that method). If a method's column is entirely empty for a
variable (e.g. ML non-precip fields not yet produced), that panel is annotated
"no data" rather than left misleadingly blank.

All panels for a given variable share one color scale so they are comparable.
Points are decimated for rendering speed (default every 6th grid cell); pass
--stride 1 for full density (slow, ~1.6M points/panel).

Run (server):
  python scripts/plot_method_fields.py --time '2025-05-08T21'
  python scripts/plot_method_fields.py --time '2025-05-08T21' --stride 4
"""

from __future__ import annotations
import argparse, glob, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("plot_fields")

# Kentucky reference outline (shared helper; lives alongside this script)
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from ky_outline import draw_ky
except Exception:
    def draw_ky(ax, **k):  # graceful no-op if helper missing
        return None

CSV_DIR = ROOT / "outputs" / "interp_csvs"
OUT_DIR = ROOT / "outputs" / "interp_figs"

METHODS = ["bilinear","nearest","cubic","optimal_interpolation","ml_analysis"]
METHOD_LABEL = {"bilinear":"Bilinear","nearest":"Nearest-neighbor","cubic":"Cubic spline",
                "optimal_interpolation":"Optimal interpolation","ml_analysis":"ML analysis"}
# variable -> (csv column, pretty name, units, colormap)
VARS = [
    ("temperature","Air temperature","\u00b0C","RdYlBu_r"),
    ("dew_point","Dew point","\u00b0C","YlGnBu"),
    ("station_pressure","Station pressure","hPa","viridis"),
    ("solar_radiation","Solar radiation","W m\u207b\u00b2","inferno"),
    ("wind_speed","Wind speed","m s\u207b\u00b9","cividis"),
    ("precipitation","Precipitation","mm","Blues"),
    ("mrms_precipitation","MRMS precipitation","mm","Blues"),
]


def load_csvs(time_tag):
    """Return {method: structured ndarray} for the given time tag."""
    import numpy as np
    data = {}
    for m in METHODS:
        matches = sorted(glob.glob(str(CSV_DIR / f"interp_{m}_*{time_tag}*.csv")))
        if not matches:
            matches = sorted(glob.glob(str(CSV_DIR / f"interp_{m}_*.csv")))
        if not matches:
            log.warning("no CSV for method %s", m); data[m] = None; continue
        p = matches[-1]
        arr = np.genfromtxt(p, delimiter=",", names=True, dtype=None, encoding="utf-8")
        data[m] = arr
        log.info("loaded %s (%d rows)", Path(p).name, arr.shape[0])
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", required=True, help="e.g. 2025-05-08T21 (matches CSV names)")
    ap.add_argument("--stride", type=int, default=6, help="decimate points for speed (default 6)")
    ap.add_argument("--point-size", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    tag = args.time.replace(":","")
    data = load_csvs(tag)
    if all(v is None for v in data.values()):
        log.error("no CSVs found in %s", CSV_DIR); sys.exit(2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = Path(args.out) if args.out else OUT_DIR / f"method_fields_{tag}.pdf"

    st = args.stride
    with PdfPages(out_pdf) as pdf:
        for col, pretty, units, cmap in VARS:
            # shared color scale across methods for this variable
            allvals = []
            for m in METHODS:
                a = data.get(m)
                if a is None or col not in a.dtype.names: continue
                v = a[col][::st]
                v = v[np.isfinite(v)]
                if v.size: allvals.append(v)
            if not allvals:
                log.warning("variable %s has no data in any method; skipping page", col); continue
            allv = np.concatenate(allvals)
            vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
            if col in ("precipitation","mrms_precipitation"):
                vmin = 0.0

            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle(f"{pretty} ({units}) \u2014 {args.time}   [all methods, shared scale]",
                         fontsize=13, fontweight="bold", y=0.98)
            axes = []
            # 5 panels: 2 rows x 3 cols, last cell for colorbar
            for i, m in enumerate(METHODS):
                ax = fig.add_subplot(2, 3, i+1)
                a = data.get(m)
                if a is None or col not in a.dtype.names or not np.isfinite(a[col][::st]).any():
                    ax.text(0.5,0.5,"no data", ha="center", va="center", fontsize=11,
                            color="#888", transform=ax.transAxes)
                    ax.set_title(METHOD_LABEL[m], fontsize=10)
                    ax.set_xticks([]); ax.set_yticks([]); axes.append((ax,None)); continue
                lon = a["longitude"][::st]; lat = a["latitude"][::st]; val = a[col][::st]
                good = np.isfinite(val)
                sc = ax.scatter(lon[good], lat[good], c=val[good], s=args.point_size,
                                cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0, marker="s")
                draw_ky(ax, color="0.15", lw=0.7)          # Kentucky reference outline
                ax.set_title(METHOD_LABEL[m], fontsize=10)
                ax.set_xlabel("lon", fontsize=8); ax.set_ylabel("lat", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.set_aspect("equal", adjustable="box")
                axes.append((ax, sc))
            # colorbar in the 6th cell
            cax = fig.add_subplot(2, 3, 6)
            cax.axis("off")
            sc = next((s for _,s in axes if s is not None), None)
            if sc is not None:
                cb = fig.colorbar(sc, ax=cax, fraction=0.6, pad=0.05)
                cb.set_label(f"{pretty} ({units})", fontsize=10)
            fig.text(0.68, 0.30, "Shared color scale across\nall five panels.\n\nML analysis columns are\npopulated only where the\nanalysis field exists on disk\n(precipitation now; other\nvariables when produced).",
                     fontsize=8, color="#555", va="top")
            plt.tight_layout(rect=[0,0,1,0.95])
            pdf.savefig(fig, dpi=140); plt.close(fig)
            log.info("page done: %s", pretty)

        d = pdf.infodict(); d["Title"] = f"Method fields {args.time}"; d["Author"] = "Kentucky Mesonet framework"

    log.info("wrote %s", out_pdf)
    print("wrote", out_pdf)


if __name__ == "__main__":
    main()
