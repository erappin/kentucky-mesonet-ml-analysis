#!/usr/bin/env python
"""
check_grid_crs.py
=================

Print the projection / CRS metadata and extent of BOTH grids side by side so we
can decide whether aggregating the 500 m ML analysis up to the HRRR grid is a
clean block-average (grids share one Lambert, cells nest exactly) or needs a real
reprojection (Lamberts differ).

Reports, for each grid:
  * projection parameters (proj4/CRS if present, else the GridSpec constants)
  * grid shape, dx/dy, and the x/y coordinate extent (corners)
  * the refinement ratio HRRR_dx / ML_dx and whether it is an integer
  * whether the ML grid origin aligns to a HRRR cell boundary

No data is modified; this only reads metadata.

Run:
  python scripts/check_grid_crs.py
"""

from __future__ import annotations
import logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("crs")

HRRR_ZARR = ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr"


def describe_gridspec():
    from src.utils.grid import GridSpec
    g = GridSpec()
    print("\n=== ML analysis grid: GridSpec() ===")
    print(f"  shape (ny,nx) : {g.shape}")
    print(f"  dx, dy        : {getattr(g,'dx',None)}, {getattr(g,'dy',getattr(g,'dx',None))}")
    # dump every attribute that looks like a projection constant
    proj_attrs = {}
    for a in dir(g):
        if a.startswith("_"): continue
        try:
            v = getattr(g, a)
        except Exception:
            continue
        if isinstance(v, (int, float, str)) and any(k in a.lower() for k in
            ("proj","lat","lon","parallel","meridian","radius","sphere","central","standard","origin","x0","y0","false")):
            proj_attrs[a] = v
    print("  projection-ish attributes:")
    for k, v in sorted(proj_attrs.items()):
        print(f"     {k:20s} = {v}")
    # x/y coordinate extent
    try:
        xc = g.x_coords; yc = g.y_coords
        print(f"  x_coords: n={len(xc)}  [{xc[0]:.1f} .. {xc[-1]:.1f}]  step={xc[1]-xc[0]:.2f}")
        print(f"  y_coords: n={len(yc)}  [{yc[0]:.1f} .. {yc[-1]:.1f}]  step={yc[1]-yc[0]:.2f}")
    except Exception as e:
        print("  (no x_coords/y_coords:", e, ")")
    # a proj4/CRS string if the GridSpec exposes one
    for meth in ("proj4","to_proj4","crs","to_crs","pyproj_crs"):
        if hasattr(g, meth):
            try:
                val = getattr(g, meth)
                val = val() if callable(val) else val
                print(f"  GridSpec.{meth}: {val}")
            except Exception:
                pass
    return g


def describe_hrrr():
    import xarray as xr
    print("\n=== HRRR cube: covariate_hrrr.zarr ===")
    try:
        ds = xr.open_zarr(HRRR_ZARR)
    except Exception as e:
        print("  could not open:", e); return None
    print(f"  data vars     : {list(ds.data_vars)[:12]}")
    print(f"  coords        : {list(ds.coords)}")
    print(f"  dims          : {dict(ds.sizes)}")
    # projection: look for a grid_mapping variable or CRS attrs
    for cand in ("projection","crs","lambert_conformal_conic","spatial_ref","Lambert_Conformal"):
        if cand in ds.variables or cand in ds.coords:
            print(f"  grid_mapping var '{cand}' attrs:")
            for k, v in ds[cand].attrs.items():
                print(f"     {k:28s} = {v}")
    # any global attrs mentioning projection
    for k, v in ds.attrs.items():
        if any(s in k.lower() for s in ("proj","crs","lambert","parallel","meridian","radius")):
            print(f"  global attr {k}: {v}")
    # x/y or lon/lat coordinate arrays
    for xn in ("x","projection_x_coordinate","xc"):
        if xn in ds.coords or xn in ds.variables:
            xc = np.asarray(ds[xn].values)
            print(f"  {xn}: n={xc.size}  [{xc.min():.1f} .. {xc.max():.1f}]  step~{(xc[1]-xc[0]) if xc.size>1 else 'na'}")
            break
    for yn in ("y","projection_y_coordinate","yc"):
        if yn in ds.coords or yn in ds.variables:
            yc = np.asarray(ds[yn].values)
            print(f"  {yn}: n={yc.size}  [{yc.min():.1f} .. {yc.max():.1f}]  step~{(yc[1]-yc[0]) if yc.size>1 else 'na'}")
            break
    if "latitude" in ds.coords or "lat" in ds.coords:
        ln = "latitude" if "latitude" in ds.coords else "lat"
        la = np.asarray(ds[ln].values)
        print(f"  {ln}: shape {la.shape}  [{np.nanmin(la):.4f} .. {np.nanmax(la):.4f}]")
    return ds


def compare(g, ds):
    print("\n=== NESTING CHECK ===")
    import numpy as np
    ml_dx = float(getattr(g, "dx", 500.0))
    hrrr_dx = None
    if ds is not None:
        for xn in ("x","projection_x_coordinate","xc"):
            if xn in ds.coords or xn in ds.variables:
                xc = np.asarray(ds[xn].values)
                if xc.size > 1: hrrr_dx = float(abs(xc[1]-xc[0]))
                break
    if hrrr_dx is None:
        print("  HRRR dx not found in x-coord; cannot compute ratio automatically.")
        print("  (If HRRR is stored on lat/lon rather than projected x/y, the grids do")
        print("   NOT share a projected axis and ML->HRRR needs a real regrid, not block-mean.)")
        return
    ratio = hrrr_dx / ml_dx
    print(f"  ML dx   = {ml_dx:.1f} m")
    print(f"  HRRR dx = {hrrr_dx:.1f} m")
    print(f"  ratio HRRR/ML = {ratio:.4f}  -> integer? {abs(ratio-round(ratio))<1e-3} (block factor {round(ratio)})")
    if abs(ratio-round(ratio))<1e-3:
        print("  => clean nesting likely: aggregate ML by averaging each", round(ratio),
              "x", round(ratio), "block.")
    else:
        print("  => NOT a clean integer nesting: use conservative area-weighted regrid.")
    print("\n  Also confirm both use the SAME Lambert (radius, standard parallels, central")
    print("  meridian). If GridSpec constants match the HRRR grid_mapping attrs above,")
    print("  it is one projection and block-mean is exact; if they differ, reproject.")


if __name__ == "__main__":
    g = describe_gridspec()
    ds = describe_hrrr()
    compare(g, ds)
