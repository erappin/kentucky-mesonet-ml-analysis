#!/usr/bin/env python
"""
ky_outline.py
=============

Shared helper that draws a Kentucky state outline onto a matplotlib Axes, for
geographic reference in the field / difference panels. Dependency-light and
network-free by default.

Resolution order (first that works wins):
  1. A boundary file the user points at via KY_BOUNDARY_GEOJSON env var or the
     boundary_path argument (GeoJSON with a Polygon/MultiPolygon). This is the
     way to get the authoritative high-resolution outline on the server -- e.g.
     the Kentucky state boundary from opengisdata.ky.gov, converted to GeoJSON.
  2. cartopy's Natural Earth states, if cartopy is installed.
  3. An embedded simplified outline (below). The southern, eastern, and western
     state-line borders are accurate; the northern Ohio-River border is a
     coarse approximation. Good enough for a reference frame, not for precise
     cartography -- if the northern border matters, supply a boundary file.

Usage in a plot script:
    from ky_outline import draw_ky
    draw_ky(ax, color="0.25", lw=0.8)   # after plotting the field on ax

The outline is drawn in lon/lat, matching the panels' axes.
"""

from __future__ import annotations
import os
import numpy as np

# Embedded simplified Kentucky boundary (lon, lat), WGS84.
# State-line borders (S, E, W) from PublicaMundi/geoplot public-domain GeoJSON;
# the northern Ohio-River border is a coarse simplification.
_KY_SIMPLE = [
    # --- eastern / Big Sandy border, north to south ---
    (-82.594358, 38.424267), (-82.621743, 38.123036), (-82.501250, 37.931343),
    (-82.342419, 37.783465), (-82.293127, 37.668449), (-82.101434, 37.553434),
    (-81.969987, 37.537003),
    # --- southern border (VA/TN), east to west, ~36.6N ---
    (-82.353373, 37.268633), (-82.720328, 37.120755), (-82.868205, 36.978355),
    (-83.136575, 36.742847), (-83.673316, 36.600446), (-84.544149, 36.594969),
    (-85.289013, 36.627831), (-86.592525, 36.655216), (-87.852221, 36.633308),
    (-88.071299, 36.677123), (-88.054868, 36.496384), (-89.298133, 36.507338),
    (-89.418626, 36.496384),
    # --- Mississippi River / Jackson Purchase, south to north ---
    (-89.363857, 36.622354), (-89.133825, 36.983832), (-89.183118, 37.038601),
    (-89.029763, 37.213863), (-88.807778, 37.146493), (-88.566475, 37.053888),
    (-88.473871, 37.354981), (-88.247399, 37.438594),
    # --- northern Ohio-River border (COARSE), west to east ---
    (-88.036386, 37.446463), (-87.639918, 37.884425), (-86.949, 37.996),
    (-86.517, 37.905), (-86.083, 37.966), (-85.628, 38.221),
    (-85.186, 38.690), (-84.812, 39.106), (-84.313, 39.078),
    (-83.968, 38.792), (-83.903347, 38.769315),
]


def _load_geojson_polygons(path):
    import json
    with open(path) as f:
        gj = json.load(f)
    polys = []

    def add_geom(geom):
        gt = geom.get("type")
        cs = geom.get("coordinates")
        if gt == "Polygon":
            polys.append(np.asarray(cs[0]))
        elif gt == "MultiPolygon":
            for poly in cs:
                polys.append(np.asarray(poly[0]))

    if gj.get("type") == "FeatureCollection":
        for feat in gj["features"]:
            props = {k.lower(): str(v).lower() for k, v in (feat.get("properties") or {}).items()}
            if any("kentucky" in v for v in props.values()) or not gj["features"][1:]:
                add_geom(feat["geometry"])
    elif gj.get("type") == "Feature":
        add_geom(gj["geometry"])
    else:
        add_geom(gj)
    return polys


def ky_polygons(boundary_path=None):
    """Return a list of (N,2) lon/lat arrays for the KY outline."""
    path = boundary_path or os.environ.get("KY_BOUNDARY_GEOJSON")
    if path and os.path.exists(path):
        try:
            polys = _load_geojson_polygons(path)
            if polys:
                return polys
        except Exception:
            pass
    # cartopy fallback
    try:
        import cartopy.io.shapereader as shpreader
        shp = shpreader.natural_earth(resolution="50m", category="cultural",
                                      name="admin_1_states_provinces_lakes")
        polys = []
        for rec in shpreader.Reader(shp).records():
            nm = (rec.attributes.get("name") or rec.attributes.get("gn_name") or "")
            if str(nm).lower() == "kentucky":
                geom = rec.geometry
                geoms = getattr(geom, "geoms", [geom])
                for g in geoms:
                    polys.append(np.asarray(g.exterior.coords))
        if polys:
            return polys
    except Exception:
        pass
    # embedded simplified fallback
    return [np.asarray(_KY_SIMPLE)]


def draw_ky(ax, boundary_path=None, color="0.25", lw=0.8, alpha=0.9, zorder=5):
    """Draw the Kentucky outline on ax (in lon/lat). Returns the list of polys."""
    polys = ky_polygons(boundary_path)
    for p in polys:
        # close the ring
        pp = np.vstack([p, p[:1]]) if not np.allclose(p[0], p[-1]) else p
        ax.plot(pp[:, 0], pp[:, 1], color=color, lw=lw, alpha=alpha,
                zorder=zorder, solid_capstyle="round")
    return polys


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    draw_ky(ax, color="k", lw=1.2)
    ax.set_aspect("equal"); ax.set_title("Kentucky reference outline")
    fig.savefig("/tmp/ky_outline_test.png", dpi=100)
    print("wrote /tmp/ky_outline_test.png")
    print("polys:", [p.shape for p in ky_polygons()])
