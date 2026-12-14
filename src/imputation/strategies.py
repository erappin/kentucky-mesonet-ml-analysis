"""
Strategy router for the four gap types.

Each function takes a station's per-variable time series with a missingness
mask and returns three arrays of the same length:

* ``filled``       — value at every position (originals preserved).
* ``uncertainty``  — 1-σ standard deviation of the imputation.
* ``method``       — small integer code identifying which strategy filled
                     each position (0 = observed, 1-4 = Type A-D).

The router for Type C (long gaps) delegates to the CSDI network; the others
are classical methods that don't require a trained neural network.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from .gap_detection import (
    GAP_OBSERVED, GAP_TYPE_A, GAP_TYPE_B, GAP_TYPE_C, GAP_TYPE_D,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Type A: short gaps — PCHIP                                                 #
# --------------------------------------------------------------------------- #
def fill_short_gaps(
    times: np.ndarray,
    values: np.ndarray,
    is_valid: np.ndarray,
    gap_type: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shape-preserving piecewise cubic Hermite interpolation.

    PCHIP avoids the overshoot that a naive cubic spline would produce
    around sharp transitions (e.g. precipitation onset). Uncertainty is
    estimated from local first-difference variability.
    """
    filled = values.copy().astype(np.float32)
    sigma = np.zeros_like(filled)

    targets = gap_type == GAP_TYPE_A
    if not targets.any():
        return filled, sigma

    if is_valid.sum() < 2:
        # Cannot interpolate at all — leave NaN-filled and flag huge sigma.
        sigma[targets] = np.inf
        return filled, sigma

    t_num = times.astype("datetime64[s]").astype(np.float64)
    interp = PchipInterpolator(
        t_num[is_valid], values[is_valid].astype(np.float64),
        extrapolate=False,
    )
    filled[targets] = interp(t_num[targets]).astype(np.float32)

    # Local first-difference std as uncertainty proxy.
    diffs = np.abs(np.diff(values[is_valid]))
    sigma_loc = float(np.nanmedian(diffs)) * 1.4826 if len(diffs) > 0 else 0.0
    sigma[targets] = sigma_loc

    return filled, sigma


# --------------------------------------------------------------------------- #
#  Type B: medium gaps — Kalman smoother                                      #
# --------------------------------------------------------------------------- #
@dataclass
class LocalLinearState:
    """Local-linear Gaussian state-space model.

    Latent state ``[level, slope]`` with process noise ``(σ_l, σ_s)`` and
    observation noise ``σ_o``. Equivalent to an exponentially-smoothed
    forecast with trend, but with proper posterior uncertainty.
    """
    sigma_level: float = 0.5
    sigma_slope: float = 0.1
    sigma_obs: float = 1.0


def _kalman_smooth(
    obs: np.ndarray,
    is_valid: np.ndarray,
    params: LocalLinearState,
    neigh: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Forward filter, backward smoother for a local-linear model.

    If ``neigh`` (mean of nearby stations after centring) is provided, it
    is used as a regression covariate on the level. This is the
    "co-kriging in time" interpretation: nearby stations inform the
    central station's level when the central station is missing.
    """
    n = len(obs)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.diag([params.sigma_level ** 2, params.sigma_slope ** 2])
    H = np.array([[1.0, 0.0]])
    R = np.array([[params.sigma_obs ** 2]])

    # Storage.
    a_pred = np.zeros((n, 2))           # predicted mean
    P_pred = np.zeros((n, 2, 2))        # predicted cov
    a_filt = np.zeros((n, 2))           # filtered mean
    P_filt = np.zeros((n, 2, 2))        # filtered cov

    a_filt[0] = [obs[0] if is_valid[0] else np.nanmean(obs[is_valid]), 0.0]
    P_filt[0] = np.diag([params.sigma_obs ** 2 * 10, params.sigma_slope ** 2 * 10])

    # ---- Forward pass ---- #
    for t in range(1, n):
        a_pred[t] = F @ a_filt[t - 1]
        P_pred[t] = F @ P_filt[t - 1] @ F.T + Q

        if is_valid[t]:
            y = obs[t]
            if neigh is not None and not np.isnan(neigh[t]):
                y = 0.5 * y + 0.5 * neigh[t]            # soft assimilation
            innov = y - (H @ a_pred[t])
            S = H @ P_pred[t] @ H.T + R
            K = (P_pred[t] @ H.T) @ np.linalg.inv(S)
            a_filt[t] = a_pred[t] + (K @ innov).ravel()
            P_filt[t] = P_pred[t] - K @ H @ P_pred[t]
        elif neigh is not None and not np.isnan(neigh[t]):
            # Use the neighbour as a noisy observation with inflated R.
            R_n = R * 4.0
            innov = neigh[t] - (H @ a_pred[t])
            S = H @ P_pred[t] @ H.T + R_n
            K = (P_pred[t] @ H.T) @ np.linalg.inv(S)
            a_filt[t] = a_pred[t] + (K @ innov).ravel()
            P_filt[t] = P_pred[t] - K @ H @ P_pred[t]
        else:
            a_filt[t] = a_pred[t]
            P_filt[t] = P_pred[t]

    # ---- Backward (RTS) smoother ---- #
    a_smooth = a_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(n - 2, -1, -1):
        try:
            J = P_filt[t] @ F.T @ np.linalg.inv(P_pred[t + 1])
        except np.linalg.LinAlgError:
            continue
        a_smooth[t] = a_filt[t] + J @ (a_smooth[t + 1] - a_pred[t + 1])
        P_smooth[t] = P_filt[t] + J @ (P_smooth[t + 1] - P_pred[t + 1]) @ J.T

    return a_smooth[:, 0], np.sqrt(np.clip(P_smooth[:, 0, 0], 0, None))


def fill_medium_gaps(
    times: np.ndarray,
    values: np.ndarray,
    is_valid: np.ndarray,
    gap_type: np.ndarray,
    neigh_mean: Optional[np.ndarray] = None,
    params: Optional[LocalLinearState] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Kalman smoother conditioned on (optional) neighbour-station means."""
    params = params or LocalLinearState()
    filled = values.copy().astype(np.float32)
    sigma = np.zeros_like(filled)

    targets = gap_type == GAP_TYPE_B
    if not targets.any():
        return filled, sigma

    if is_valid.sum() < 5:
        sigma[targets] = np.inf
        return filled, sigma

    smoothed, smoothed_sigma = _kalman_smooth(
        values.astype(np.float64),
        is_valid,
        params,
        neigh=neigh_mean.astype(np.float64) if neigh_mean is not None else None,
    )
    filled[targets] = smoothed[targets].astype(np.float32)
    sigma[targets] = smoothed_sigma[targets].astype(np.float32)
    return filled, sigma


# --------------------------------------------------------------------------- #
#  Type D: sensor-specific gaps — cross-variable regression                   #
# --------------------------------------------------------------------------- #
def fill_sensor_specific(
    variable: str,
    sibling_values: Dict[str, np.ndarray],
    sibling_valid: Dict[str, np.ndarray],
    gap_type: np.ndarray,
    regressors: Dict[str, "CrossVarRegressor"],
) -> Tuple[np.ndarray, np.ndarray]:
    """Use a pre-trained cross-variable regressor to fill Type D gaps.

    Example: RH sensor failed while T and Tᵈ are still reporting — recover
    RH analytically from Magnus–Tetens. For variables without a simple
    closed-form relation we use a small per-variable MLP fitted on the
    training set; if no regressor exists we fall back to NaN with infinite
    sigma.
    """
    base = sibling_values[variable]
    filled = base.copy().astype(np.float32)
    sigma = np.zeros_like(filled)

    targets = gap_type == GAP_TYPE_D
    if not targets.any():
        return filled, sigma

    reg = regressors.get(variable)
    if reg is None:
        sigma[targets] = np.inf
        return filled, sigma

    inputs = reg.gather_inputs(sibling_values, sibling_valid)
    feasible = targets & reg.input_available(sibling_valid)
    if not feasible.any():
        sigma[targets] = np.inf
        return filled, sigma

    pred_mean, pred_sigma = reg.predict(inputs[feasible])
    filled[feasible] = pred_mean.astype(np.float32)
    sigma[feasible] = pred_sigma.astype(np.float32)

    # Anything in target but not feasible stays NaN with infinite sigma.
    still_missing = targets & ~feasible
    sigma[still_missing] = np.inf
    return filled, sigma


@dataclass
class CrossVarRegressor:
    """Pluggable cross-variable predictor.

    The default implementation is a ridge regression in feature space.
    For (T, Tᵈ) → RH and (T, RH) → Tᵈ we register analytical formulas
    in ``register_analytical_regressors``.
    """
    input_vars: List[str]
    predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]

    def gather_inputs(
        self,
        values: Dict[str, np.ndarray],
        valid: Dict[str, np.ndarray],
    ) -> np.ndarray:
        cols = [values[v] for v in self.input_vars]
        return np.stack(cols, axis=-1)

    def input_available(self, valid: Dict[str, np.ndarray]) -> np.ndarray:
        avail = np.ones_like(next(iter(valid.values())), dtype=bool)
        for v in self.input_vars:
            avail &= valid[v]
        return avail

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.predict_fn(X)


def register_analytical_regressors() -> Dict[str, CrossVarRegressor]:
    """Closed-form Magnus–Tetens regressors for the (T, Tᵈ, RH) triangle."""
    a, b = 17.625, 243.04

    def rh_from_t_td(X: np.ndarray):
        t, td = X[:, 0], X[:, 1]
        es_t = np.exp(a * t / (b + t))
        es_td = np.exp(a * td / (b + td))
        rh = np.clip(100.0 * es_td / es_t, 0.0, 100.0)
        return rh, np.full_like(rh, 2.0)        # ~2 % uncertainty from sensor noise

    def td_from_t_rh(X: np.ndarray):
        t, rh = X[:, 0], np.clip(X[:, 1], 0.01, 100.0)
        gamma = np.log(rh / 100.0) + a * t / (b + t)
        td = b * gamma / (a - gamma)
        return td, np.full_like(td, 0.7)        # ~0.7 °C uncertainty

    return {
        "RH": CrossVarRegressor(["T", "Td"], rh_from_t_td),
        "Td": CrossVarRegressor(["T", "RH"], td_from_t_rh),
    }
