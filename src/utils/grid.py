"""
Grid construction and coordinate transformations.

The analysis grid is defined in Lambert Conformal Conic (LCC) projection
matching the HRRR native grid (lat_0=38.5, lon_0=-97.5), which allows direct
sampling of HRRR fields without an additional reprojection pass. The grid is
parameterized so the same code can produce 500 m / 1-hour analyses or
100 m / 5-min analyses.

Key conventions
---------------
- All internal arrays are (y, x) row-major with y increasing northward
  (descending row index, ascending y-coordinate) — i.e. standard xarray.
- Time is UTC, naive datetime64[ns]. Local time conversion happens only at
  display.
- Distances in metres; everything else SI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pyproj
import xarray as xr


# Lambert Conformal Conic matching HRRR's native projection.
HRRR_LCC_CRS = pyproj.CRS.from_proj4(
    "+proj=lcc +lat_0=38.5 +lon_0=-97.5 "
    "+lat_1=38.5 +lat_2=38.5 +R=6371229 +units=m +no_defs"
)
WGS84 = pyproj.CRS.from_epsg(4326)


# --------------------------------------------------------------------------- #
#  Grid specification                                                         #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GridSpec:
    """Immutable description of the analysis grid.

    Attributes
    ----------
    lon_min, lon_max, lat_min, lat_max
        WGS84 bounding box of the analysis domain (Kentucky + ~50 km buffer).
    dx
        Spatial resolution in metres (e.g. 500.0 for the default grid).
    dt_minutes
        Temporal cadence in minutes (e.g. 60 for hourly).
    crs
        Projection used for the regular grid. Defaults to HRRR's LCC.
    """

    lon_min: float = -89.95
    lon_max: float = -81.45
    lat_min: float = 36.00
    lat_max: float = 39.70
    dx: float = 500.0
    dt_minutes: int = 60
    crs: pyproj.CRS = HRRR_LCC_CRS

    # ------------------------------------------------------------------ #
    #  Derived properties                                                #
    # ------------------------------------------------------------------ #
    @property
    def projected_bounds(self) -> Tuple[float, float, float, float]:
        """Return (x_min, y_min, x_max, y_max) of the bounding box in the grid CRS."""
        tx = pyproj.Transformer.from_crs(WGS84, self.crs, always_xy=True)
        # Sample bbox corners + midpoints to capture distortion accurately.
        lons = np.array([self.lon_min, self.lon_max, self.lon_min, self.lon_max,
                         (self.lon_min + self.lon_max) / 2])
        lats = np.array([self.lat_min, self.lat_min, self.lat_max, self.lat_max,
                         (self.lat_min + self.lat_max) / 2])
        xs, ys = tx.transform(lons, lats)
        # Snap outward to dx to ensure full domain coverage.
        xmin = np.floor(xs.min() / self.dx) * self.dx
        xmax = np.ceil(xs.max() / self.dx) * self.dx
        ymin = np.floor(ys.min() / self.dx) * self.dx
        ymax = np.ceil(ys.max() / self.dx) * self.dx
        return xmin, ymin, xmax, ymax

    @property
    def shape(self) -> Tuple[int, int]:
        """Return (ny, nx)."""
        xmin, ymin, xmax, ymax = self.projected_bounds
        nx = int(round((xmax - xmin) / self.dx))
        ny = int(round((ymax - ymin) / self.dx))
        return ny, nx

    @property
    def x_coords(self) -> np.ndarray:
        """Projected x coordinates at cell centres (length nx)."""
        xmin, _, _, _ = self.projected_bounds
        ny, nx = self.shape
        return xmin + (np.arange(nx) + 0.5) * self.dx

    @property
    def y_coords(self) -> np.ndarray:
        """Projected y coordinates at cell centres (length ny), ascending."""
        _, ymin, _, _ = self.projected_bounds
        ny, nx = self.shape
        return ymin + (np.arange(ny) + 0.5) * self.dx

    @property
    def n_cells(self) -> int:
        ny, nx = self.shape
        return ny * nx

    # ------------------------------------------------------------------ #
    #  Coordinate transformations                                        #
    # ------------------------------------------------------------------ #
    def lonlat_to_xy(self, lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project WGS84 lon/lat arrays to grid CRS metres."""
        tx = pyproj.Transformer.from_crs(WGS84, self.crs, always_xy=True)
        return tx.transform(lon, lat)

    def xy_to_lonlat(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse of :meth:`lonlat_to_xy`."""
        tx = pyproj.Transformer.from_crs(self.crs, WGS84, always_xy=True)
        return tx.transform(x, y)

    def lonlat_to_indices(
        self, lon: np.ndarray, lat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map lon/lat to (row, col) indices on the grid.

        Out-of-domain points yield negative or out-of-range indices; the
        caller is responsible for masking.
        """
        x, y = self.lonlat_to_xy(np.asarray(lon), np.asarray(lat))
        xmin, ymin, _, _ = self.projected_bounds
        col = np.floor((x - xmin) / self.dx).astype(np.int32)
        row = np.floor((y - ymin) / self.dx).astype(np.int32)
        return row, col

    # ------------------------------------------------------------------ #
    #  Lon/lat fields (for output)                                       #
    # ------------------------------------------------------------------ #
    def lonlat_fields(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2-D arrays (ny, nx) of cell-centre lon and lat in WGS84."""
        x2d, y2d = np.meshgrid(self.x_coords, self.y_coords)
        lon, lat = self.xy_to_lonlat(x2d, y2d)
        return lon, lat

    # ------------------------------------------------------------------ #
    #  xarray scaffolding                                                #
    # ------------------------------------------------------------------ #
    def empty_dataset(self, variables: dict[str, np.dtype]) -> xr.Dataset:
        """Build an empty xarray Dataset with the grid's coordinate metadata.

        Parameters
        ----------
        variables
            Mapping ``{var_name: dtype}``. Each variable is created as a
            (time=0, y, x) array; the caller appends along ``time`` during
            inference.
        """
        ny, nx = self.shape
        lon2d, lat2d = self.lonlat_fields()
        ds = xr.Dataset(
            coords={
                "x": ("x", self.x_coords.astype(np.float64)),
                "y": ("y", self.y_coords.astype(np.float64)),
                "lon": (("y", "x"), lon2d.astype(np.float32)),
                "lat": (("y", "x"), lat2d.astype(np.float32)),
                "time": ("time", np.zeros(0, dtype="datetime64[ns]")),
            }
        )
        ds["x"].attrs.update(units="m", standard_name="projection_x_coordinate")
        ds["y"].attrs.update(units="m", standard_name="projection_y_coordinate")
        ds["lon"].attrs.update(units="degrees_east", standard_name="longitude")
        ds["lat"].attrs.update(units="degrees_north", standard_name="latitude")
        ds.attrs["crs_proj4"] = self.crs.to_proj4()
        ds.attrs["dx_m"] = float(self.dx)
        ds.attrs["dt_minutes"] = int(self.dt_minutes)

        for name, dtype in variables.items():
            ds[name] = (("time", "y", "x"), np.zeros((0, ny, nx), dtype=dtype))
        return ds


# --------------------------------------------------------------------------- #
#  Time vector helpers                                                        #
# --------------------------------------------------------------------------- #
def build_time_index(start: str, end: str, dt_minutes: int) -> np.ndarray:
    """Inclusive UTC time index at the given cadence."""
    return np.arange(
        np.datetime64(start, "ns"),
        np.datetime64(end, "ns") + np.timedelta64(1, "ns"),
        np.timedelta64(dt_minutes, "m").astype("timedelta64[ns]"),
        dtype="datetime64[ns]",
    )
