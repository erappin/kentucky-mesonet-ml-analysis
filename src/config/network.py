"""
src/config/network.py

Single source of truth for everything that differs between the Kentucky and
New York deployments of the analysis framework.

Design constraints
------------------
1. This module imports nothing from the rest of the package. GridSpec in
   src/utils/grid.py imports *from* here, so any dependency in the other
   direction would create a cycle.

2. There is no implicit default network. Before Part C, GridSpec() silently
   meant Kentucky, and 34 call sites relied on that. Now the network must be
   declared, either through the MESONET_NETWORK environment variable or by
   calling set_active_network(). An undeclared network raises rather than
   guessing, because the failure mode being prevented (New York stations on a
   Kentucky grid) is silent and only surfaces several stages downstream as
   unexplained skill loss.

3. Scripts that reproduce Paper A or Paper B artifacts must NOT follow the
   ambient setting. They pin explicitly with for_network("ky"). Otherwise a
   stray environment variable regenerates published figures on the wrong
   domain.

Usage
-----
    # in a launcher, before python starts
    export MESONET_NETWORK=ny

    # in pipeline code (follows the active network)
    from src.config.network import active_network
    net = active_network()

    # in Paper A artifact code (pinned, ignores the environment)
    from src.config.network import for_network
    net = for_network("ky")
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional

ENV_VAR = "MESONET_NETWORK"

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
#  Specification                                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NetworkSpec:
    """Everything that differs between deployments.

    Anything NOT in this dataclass is, by construction, held fixed across
    networks. That is the machine-readable form of the Part C transfer
    protocol table: if a quantity is here it may be refit, and if it is not
    here it must be identical in both deployments.
    """

    name: str
    long_name: str

    # --- analysis domain (WGS84 bounding box, state plus buffer) ---
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    dx: float = 500.0
    dt_minutes: int = 60

    # --- data locations ---
    station_cache: Optional[Path] = None
    station_meta: Optional[Path] = None
    static_zarr: Optional[Path] = None
    hrrr_zarr: Optional[Path] = None
    mask_path: Optional[Path] = None
    dem_dir: Optional[Path] = None

    # --- sanity checks ---
    n_stations_expected: Optional[int] = None

    # --- provenance ---
    bounds_status: str = "unverified"

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.lon_min, self.lat_min, self.lon_max, self.lat_max)

    def provenance(self) -> Dict[str, str]:
        """Flat dict suitable for stamping into zarr attrs or a CSV header.

        Every artifact the pipeline writes should carry this. A grid mismatch
        that is recorded is a five-minute problem; one that is not recorded is
        a week.
        """
        d = asdict(self)
        return {k: ("" if v is None else str(v)) for k, v in d.items()}


# --------------------------------------------------------------------------- #
#  Registry                                                                    #
# --------------------------------------------------------------------------- #
_DATA = REPO_ROOT / "data"

KY = NetworkSpec(
    name="ky",
    long_name="Kentucky Mesonet",
    # These are the values that were baked into GridSpec as defaults.
    lon_min=-89.95,
    lon_max=-81.45,
    lat_min=36.00,
    lat_max=39.70,
    dx=500.0,
    dt_minutes=60,
    station_cache=_DATA / "cache" / "stations.parquet",
    station_meta=None,          # TODO: point at the KY site metadata CSV
    static_zarr=_DATA / "static" / "static.zarr",
    dem_dir=REPO_ROOT / "SRTM",
    hrrr_zarr=_DATA / "cache" / "hrrr" / "covariate_hrrr.zarr",
    mask_path=None,             # TODO: point at the KY state mask
    n_stations_expected=86,
    bounds_status="verified: reproduces the Part A analysis grid exactly",
)

NY = NetworkSpec(
    name="ny",
    long_name="New York State Mesonet",
    # Domain derived from station extremes by derive_ny_bounds.py on 2026-08-04,
    # unioned with the New York State extent and grown until every station
    # clears the projected boundary by at least 50 km. Grid is 1317 x 1534
    # cells at 500 m. Regenerate with derive_ny_bounds.py if the station
    # roster changes.
    lon_min=-79.8124,
    lon_max=-71.7017,
    lat_min=40.4274,
    lat_max=45.0659,
    dx=500.0,
    dt_minutes=60,
    station_cache=Path("/home/pythoneric/NYprop/data/processed/stations_ny.parquet"),
    station_meta=Path("/home/pythoneric/NYprop/data/processed/stations_ny_meta.csv"),
    static_zarr=Path("/home/pythoneric/NYprop/data/static/static_ny.zarr"),
    dem_dir=Path("/home/pythoneric/NYprop/data/SRTM_NY"),
    hrrr_zarr=Path("/home/pythoneric/NYprop/data/cache/hrrr/covariate_hrrr_ny.zarr"),
    mask_path=Path("/home/pythoneric/NYprop/data/static/mask_ny.npz"),
    n_stations_expected=127,
    bounds_status="verified against station extremes and NY state extent, min station margin 55.9 km",
)

NETWORKS: Dict[str, NetworkSpec] = {"ky": KY, "ny": NY}


# --------------------------------------------------------------------------- #
#  Resolution                                                                  #
# --------------------------------------------------------------------------- #
_override: Optional[str] = None


class NetworkNotDeclared(RuntimeError):
    """Raised when code needs a network and none has been declared."""


def for_network(name: str) -> NetworkSpec:
    """Return a specific network, ignoring the ambient setting entirely.

    Use this in any script that reproduces a published artifact. Pinning is
    the point: these scripts must not follow an environment variable.
    """
    key = name.strip().lower()
    if key not in NETWORKS:
        raise KeyError(f"unknown network {name!r}; known: {sorted(NETWORKS)}")
    return NETWORKS[key]


def set_active_network(name: str) -> NetworkSpec:
    """Set the active network programmatically, overriding the environment."""
    global _override
    spec = for_network(name)
    _override = spec.name
    return spec


def clear_active_network() -> None:
    global _override
    _override = None


def active_network() -> NetworkSpec:
    """Return the declared network, or raise.

    There is deliberately no fallback. A default here would reintroduce the
    exact silent failure this module exists to prevent.
    """
    if _override is not None:
        return NETWORKS[_override]

    raw = os.environ.get(ENV_VAR)
    if raw is None or not raw.strip():
        raise NetworkNotDeclared(
            f"No analysis network declared. Set {ENV_VAR} to one of "
            f"{sorted(NETWORKS)} before running, for example:\n"
            f"    export {ENV_VAR}=ky\n"
            f"or call set_active_network(...) in-process. This used to default "
            f"to Kentucky, which silently produced a Kentucky grid for "
            f"non-Kentucky stations."
        )
    key = raw.strip().lower()
    if key not in NETWORKS:
        raise NetworkNotDeclared(
            f"{ENV_VAR}={raw!r} is not a known network; known: {sorted(NETWORKS)}"
        )
    return NETWORKS[key]


def describe_active() -> str:
    """One-line banner for logs. Every launcher should print this."""
    try:
        n = active_network()
    except NetworkNotDeclared as exc:
        return f"NETWORK: <undeclared> ({exc.__class__.__name__})"
    return (
        f"NETWORK: {n.name} ({n.long_name})  "
        f"bbox=({n.lon_min}, {n.lat_min}, {n.lon_max}, {n.lat_max})  "
        f"dx={n.dx:.0f} m  bounds_status={n.bounds_status}"
    )


# --------------------------------------------------------------------------- #
#  Guards                                                                      #
# --------------------------------------------------------------------------- #
def assert_network(expected: str) -> NetworkSpec:
    """Fail fast if the active network is not the one this code assumes.

    Put this at the top of any script whose outputs are network-specific, so
    that a mis-set environment variable stops the run instead of writing a
    wrongly-labelled artifact.
    """
    n = active_network()
    if n.name != expected.strip().lower():
        raise RuntimeError(
            f"This script requires network {expected!r} but the active network "
            f"is {n.name!r}. Refusing to run."
        )
    return n


def assert_bounds_verified(spec: NetworkSpec) -> None:
    """Refuse to build expensive artifacts on unverified bounds."""
    if spec.bounds_status.lower().startswith(("provisional", "unverified")):
        raise RuntimeError(
            f"Network {spec.name!r} has bounds_status={spec.bounds_status!r}. "
            f"Confirm the domain against station extremes and update the "
            f"NetworkSpec before building the static or HRRR cube; rebuilding "
            f"either after the fact is expensive."
        )


if __name__ == "__main__":
    print(describe_active())
    for k, v in NETWORKS.items():
        print(f"\n[{k}] {v.long_name}")
        print(f"  bbox   : {v.bbox}")
        print(f"  dx     : {v.dx} m, dt {v.dt_minutes} min")
        print(f"  stations expected: {v.n_stations_expected}")
        print(f"  bounds : {v.bounds_status}")
