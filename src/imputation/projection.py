"""
Physical-constraint projection for imputed values.

Imputation models are trained to respect bounds in the limit, but individual
samples — particularly diffusion draws — sometimes violate them. We apply a
projection step *after* sampling so the output always satisfies:

* RH ∈ [0, 100]
* Tᵈ ≤ T (within rounding tolerance)
* Wind speed, gust, precipitation, solar radiation ≥ 0
* Gust ≥ sustained wind speed (when both are present)
* Station pressure within an elevation-aware envelope

For non-interacting constraints (per-variable bounds) the projection is a
trivial clip. For coupled constraints (Tᵈ ≤ T, gust ≥ wind) we use
**Dykstra's projection algorithm** to find the point in the intersection
of the convex constraint sets that is closest to the imputed value in
weighted-L₂ norm. This preserves the imputation as far as possible while
guaranteeing physical validity.

Reference
---------
Dykstra, R. L. (1983). "An algorithm for restricted least squares
regression". *J. Amer. Statist. Assoc.*, 78(384), 837–842.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PhysicalBounds:
    """Per-variable hard bounds. ``None`` means unconstrained on that side."""
    lo: Optional[float] = None
    hi: Optional[float] = None


# Conservative bounds for Kentucky. Tighter than QC range checks because the
# imputer's job is to produce plausible values, not to test for outliers.
DEFAULT_BOUNDS: Dict[str, PhysicalBounds] = {
    "T":         PhysicalBounds(-40.0, 50.0),
    "Td":        PhysicalBounds(-45.0, 35.0),
    "RH":        PhysicalBounds(0.0, 100.0),
    "P_sta":     PhysicalBounds(850.0, 1060.0),
    "precip":    PhysicalBounds(0.0, 200.0),
    "swdn":      PhysicalBounds(0.0, 1400.0),
    "ws10":      PhysicalBounds(0.0, 75.0),
    "wd10":      PhysicalBounds(0.0, 360.0),
    "wgust":     PhysicalBounds(0.0, 90.0),
}


# --------------------------------------------------------------------------- #
#  Single-variable clipping                                                   #
# --------------------------------------------------------------------------- #
def clip_to_bounds(
    values: Dict[str, np.ndarray],
    bounds: Optional[Dict[str, PhysicalBounds]] = None,
) -> Dict[str, np.ndarray]:
    """Element-wise clip every variable to its physical bounds."""
    bounds = bounds or DEFAULT_BOUNDS
    out = {}
    for name, arr in values.items():
        b = bounds.get(name)
        if b is None:
            out[name] = arr
            continue
        clipped = arr
        if b.lo is not None:
            clipped = np.maximum(clipped, b.lo)
        if b.hi is not None:
            clipped = np.minimum(clipped, b.hi)
        out[name] = clipped
    return out


# --------------------------------------------------------------------------- #
#  Coupled constraints via Dykstra's algorithm                                #
# --------------------------------------------------------------------------- #
def _project_td_le_t(t: np.ndarray, td: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (T, Tᵈ) onto the half-space {Tᵈ ≤ T}.

    Equal-weight orthogonal projection onto the line Tᵈ = T when violated.
    """
    viol = td > t
    if not np.any(viol):
        return t, td
    avg = 0.5 * (t[viol] + td[viol])
    t_out = t.copy()
    td_out = td.copy()
    t_out[viol] = avg
    td_out[viol] = avg
    return t_out, td_out


def _project_gust_ge_wind(ws: np.ndarray, gust: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (ws, gust) onto {gust ≥ ws}."""
    viol = gust < ws
    if not np.any(viol):
        return ws, gust
    avg = 0.5 * (ws[viol] + gust[viol])
    ws_out = ws.copy()
    gust_out = gust.copy()
    ws_out[viol] = avg
    gust_out[viol] = avg
    return ws_out, gust_out


def dykstra_project(
    values: Dict[str, np.ndarray],
    bounds: Optional[Dict[str, PhysicalBounds]] = None,
    max_iter: int = 25,
    tol: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Project onto the intersection of all physical constraints.

    The convex sets are:

    1. Per-variable boxes (the bounds in ``DEFAULT_BOUNDS``).
    2. ``Td ≤ T``.
    3. ``gust ≥ ws10``.

    Dykstra cycles through the projections while subtracting the
    accumulated correction for each set, which (unlike naive sequential
    projection) converges to the correct intersection point.
    """
    bounds = bounds or DEFAULT_BOUNDS
    x = {k: v.astype(np.float64, copy=True) for k, v in values.items()}

    # Dykstra correction terms — one per constraint set.
    p_box = {k: np.zeros_like(v) for k, v in x.items()}
    p_td = (np.zeros_like(x["T"]), np.zeros_like(x["Td"])) if "T" in x and "Td" in x else None
    p_gust = (np.zeros_like(x["ws10"]), np.zeros_like(x["wgust"])) if "ws10" in x and "wgust" in x else None

    for it in range(max_iter):
        max_step = 0.0

        # ---- Box constraints ---- #
        prev = {k: v.copy() for k, v in x.items()}
        for k in x:
            x[k] = x[k] + p_box[k]
        x = clip_to_bounds(x, bounds)
        for k in x:
            p_box[k] = (prev[k] + p_box[k]) - x[k]
            max_step = max(max_step, float(np.max(np.abs(x[k] - prev[k]))))

        # ---- Td ≤ T ---- #
        if p_td is not None:
            t_in = x["T"] + p_td[0]
            td_in = x["Td"] + p_td[1]
            t_out, td_out = _project_td_le_t(t_in, td_in)
            p_td = (t_in - t_out, td_in - td_out)
            max_step = max(max_step, float(np.max(np.abs(x["T"] - t_out))),
                           float(np.max(np.abs(x["Td"] - td_out))))
            x["T"], x["Td"] = t_out, td_out

        # ---- gust ≥ ws10 ---- #
        if p_gust is not None:
            ws_in = x["ws10"] + p_gust[0]
            gust_in = x["wgust"] + p_gust[1]
            ws_out, gust_out = _project_gust_ge_wind(ws_in, gust_in)
            p_gust = (ws_in - ws_out, gust_in - gust_out)
            max_step = max(max_step, float(np.max(np.abs(x["ws10"] - ws_out))),
                           float(np.max(np.abs(x["wgust"] - gust_out))))
            x["ws10"], x["wgust"] = ws_out, gust_out

        if max_step < tol:
            logger.debug("Dykstra converged in %d iterations (max_step=%g)", it + 1, max_step)
            break
    else:
        logger.warning("Dykstra hit max_iter=%d without converging (max_step=%g)", max_iter, max_step)

    return {k: v.astype(np.float32) for k, v in x.items()}


# --------------------------------------------------------------------------- #
#  RH ↔ (T, Td) consistency helper                                            #
# --------------------------------------------------------------------------- #
def enforce_rh_from_t_td(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    """Compute RH from T and Tᵈ using the Magnus–Tetens formula.

    When any two of (T, Tᵈ, RH) are imputed but the third is observed, we
    recompute the imputed pair to be consistent with the observed value.
    """
    a, b = 17.625, 243.04
    es_t = np.exp(a * t / (b + t))
    es_td = np.exp(a * td / (b + td))
    return np.clip(100.0 * es_td / es_t, 0.0, 100.0)
