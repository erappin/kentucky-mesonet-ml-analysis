"""CRPS-quantile machinery for the precipitation and gust U-Net heads.

Per METHODOLOGY 7.1(b): the Attention U-Net is "trained with mean squared error
for Gaussian-like variables and with the CRPS-quantile loss for precipitation
and gust," with (7.1b output-head constraints) "a non-negativity constraint via
a softplus output head, and a penalty on negative QPE residuals against MRMS."

This module provides, for those two variables only:
  * build_monotone_quantiles : raw K-channel model output -> non-crossing
    quantiles with a softplus floor that guarantees the predicted value is
    >= 0 in physical space (the softplus output head + monotonicity).
  * quantile_pinball_loss     : the masked CRPS-quantile (pinball) training loss.
  * crps_from_quantiles       : a CRPS estimate from the discrete quantiles, for
    evaluation/reporting in physical units.

The MRMS negative-QPE-residual penalty is DEFERRED: MRMS is not yet wired into
the dataset. A hook (mrms_residual_penalty) is stubbed so it can be added when
the MRMS covariate/validation layer exists, without reshaping this API.

Design notes
------------
* Variables that use this path: precip / precip_5min (log1p-z normalized) and
  wind_gust_5min (z-score normalized). Both are physically >= 0.
* The head works in the variable's NORMALIZED space (the same space the dataset
  target lives in), so no dataset change is needed. Non-negativity in physical
  space corresponds to a hard floor in normalized space:
      precip:  log1p(0) = 0  -> z_floor = (0 - mean)/std = -mean/std
      gust:    value 0       -> z_floor = (0 - mean)/std = -mean/std
  i.e. z_floor = -mean/std for both families. The softplus base is shifted to
  this floor so every quantile is >= z_floor  <=>  physical value >= 0.
* CRPS(F, y) = 2 * integral_0^1 pinball_tau dtau  (Gneiting & Raftery 2007),
  so with quantiles at levels {tau_k}: CRPS ~= (2/K) * sum_k pinball_{tau_k}.
  The training loss drops the constant 2 (it only scales the gradient); the
  eval CRPS keeps it so the reported number is a proper CRPS estimate.
"""

from __future__ import annotations

import numpy as np

# torch is imported lazily inside the functions that need it, so the numpy-only
# helpers (crps_from_quantiles, z_floor_for) can be used — and unit-tested — in
# environments without torch (e.g. a CPU preflight on a head node).

# Variables routed through the CRPS-quantile head (everything else uses MSE).
QUANTILE_VARIABLES = {"precip", "precip_5min", "wind_gust_5min"}

# Default quantile levels. Median (0.5) is the deterministic point prediction
# that enters the stacker and the RMSE/MAE/bias/R2 metrics.
DEFAULT_QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def is_quantile_variable(variable: str) -> bool:
    return variable in QUANTILE_VARIABLES


def z_floor_for(norm: dict) -> float:
    """Normalized-space floor below which the physical value would be < 0.

    For both the log1p-z (precip) and z-score (gust) families the physical zero
    maps to (0 - mean)/std because log1p(0) = 0. Returns -mean/std.
    """
    mean = float(norm.get("mean", 0.0))
    std = float(norm.get("std", 1.0)) or 1.0
    return -mean / std


def build_monotone_quantiles(raw, z_floor: float):
    """Map raw (B, K, H, W) model output to non-crossing quantiles.

    q[:,0]   = z_floor + softplus(raw[:,0])         (>= z_floor  ->  value >= 0)
    q[:,k]   = q[:,k-1] + softplus(raw[:,k])        (non-decreasing in k)

    The first softplus is the non-negativity "output head"; the cumulative
    softplus deltas guarantee the quantiles do not cross.
    """
    import torch
    import torch.nn.functional as F
    base = z_floor + F.softplus(raw[:, :1])          # (B,1,H,W)
    if raw.shape[1] == 1:
        return base
    deltas = F.softplus(raw[:, 1:])                   # (B,K-1,H,W) >= 0
    return torch.cat([base, base + torch.cumsum(deltas, dim=1)], dim=1)


def quantile_pinball_loss(quantiles, target, mask, taus):
    """Masked CRPS-quantile (pinball) loss, averaged over valid cells & levels.

    quantiles : (B, K, H, W) monotone quantiles in normalized space
    target    : (B, 1, H, W) normalized target (broadcasts over K)
    mask      : (B, 1, H, W) in {0,1}; only held-out station cells contribute
    taus      : (K,) quantile levels (tensor)
    """
    import torch
    err = target - quantiles                          # (B,K,H,W)
    t = taus.view(1, -1, 1, 1).to(err.dtype)
    pin = torch.maximum(t * err, (t - 1.0) * err)     # (B,K,H,W)
    K = quantiles.shape[1]
    denom = mask.sum().clamp_min(1.0) * K
    return (pin * mask).sum() / denom


def crps_from_quantiles(q_phys: np.ndarray, y_phys: np.ndarray,
                        taus: np.ndarray) -> np.ndarray:
    """Per-sample CRPS estimate (physical units) from discrete quantiles.

    q_phys : (N, K) denormalized quantiles (physical units), non-decreasing
    y_phys : (N,)   observations (physical units)
    taus   : (K,)   levels
    returns: (N,)   CRPS estimate = (2/K) * sum_k pinball_{tau_k}
    """
    y = y_phys[:, None]                                # (N,1)
    err = y - q_phys                                   # (N,K)
    t = taus[None, :]
    pin = np.maximum(t * err, (t - 1.0) * err)         # (N,K)
    return 2.0 * pin.mean(axis=1)                      # (N,)


def mrms_residual_penalty(*args, **kwargs):
    """DEFERRED hook for the METHODOLOGY 7.1b penalty on negative QPE residuals
    vs MRMS. MRMS is not yet wired into the dataset; wire this when it is.
    Returns 0 so it can be added to the loss as a no-op today."""
    import torch
    return torch.zeros((), dtype=torch.float32)
