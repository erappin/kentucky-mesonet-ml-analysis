"""
Conformal calibration of imputation uncertainty.

The diffusion imputer produces an ensemble of K samples per gap, from which
we form empirical quantiles ``q_alpha``, ``q_1-alpha``. These intervals
are usually well-calibrated near the centre of the training distribution
but become miscalibrated on rare events.

We post-hoc rescale them with **Conformalized Quantile Regression (CQR;
Romano, Patterson & Candès, 2019)**. On a held-out calibration set we
compute non-conformity scores

    e_i = max(q_alpha(x_i) − y_i,  y_i − q_{1-alpha}(x_i))

i.e. how far observation ``y_i`` falls outside the interval. The
(1−α)(1 + 1/n)-th empirical quantile ``Q̂`` of these scores defines an
additive adjustment to the interval:

    [q_alpha(x) − Q̂,  q_{1-alpha}(x) + Q̂]

By the CQR theorem this interval has marginal coverage ≥ 1−α on exchangeable
data, regardless of how miscalibrated the underlying quantiles were.

We fit one ``Q̂`` per variable; for very heteroskedastic variables
(precipitation, wind gust) we additionally stratify by predicted magnitude
decile to recover *conditional* coverage.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ConformalCalibrator:
    """Per-variable additive conformal adjustment."""

    alpha: float = 0.10                                 # → 90 % nominal coverage
    n_strata: int = 1                                   # > 1 enables stratified CQR
    adjustments: Dict[str, np.ndarray] = field(default_factory=dict)
    strata_edges: Dict[str, np.ndarray] = field(default_factory=dict)

    # --------------------------------------------------------------------- #
    #  Fitting                                                              #
    # --------------------------------------------------------------------- #
    def fit_variable(
        self,
        var: str,
        y_true: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
    ) -> None:
        """Compute Q̂ for one variable.

        Parameters
        ----------
        y_true
            Observed values on the calibration set (typically validation
            year 2024 with synthetic masks applied).
        q_lo, q_hi
            Predicted lower / upper quantiles from the imputer
            corresponding to coverage level ``1 − alpha``.
        """
        y_true = np.asarray(y_true)
        q_lo = np.asarray(q_lo)
        q_hi = np.asarray(q_hi)
        scores = np.maximum(q_lo - y_true, y_true - q_hi)

        if self.n_strata == 1:
            n = len(scores)
            level = np.ceil((n + 1) * (1 - self.alpha)) / n
            level = float(np.clip(level, 0.0, 1.0))
            q_hat = float(np.quantile(scores, level))
            self.adjustments[var] = np.array([q_hat], dtype=np.float32)
            self.strata_edges[var] = np.array([], dtype=np.float32)
            return

        # Stratified: bin by predicted magnitude (mid-quantile = (q_lo+q_hi)/2)
        mid = 0.5 * (q_lo + q_hi)
        edges = np.quantile(mid, np.linspace(0, 1, self.n_strata + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        idx = np.digitize(mid, edges[1:-1])

        q_hats = np.zeros(self.n_strata, dtype=np.float32)
        for k in range(self.n_strata):
            sub = scores[idx == k]
            if len(sub) < 30:
                # Too few points — fall back to global quantile.
                level = float(np.clip(np.ceil((len(scores) + 1) * (1 - self.alpha)) / max(len(scores), 1), 0, 1))
                q_hats[k] = float(np.quantile(scores, level))
            else:
                level = float(np.clip(np.ceil((len(sub) + 1) * (1 - self.alpha)) / len(sub), 0, 1))
                q_hats[k] = float(np.quantile(sub, level))

        self.adjustments[var] = q_hats
        self.strata_edges[var] = edges[1:-1].astype(np.float32)

    # --------------------------------------------------------------------- #
    #  Apply                                                                #
    # --------------------------------------------------------------------- #
    def apply(
        self,
        var: str,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated (lower, upper) bounds for ``var``."""
        if var not in self.adjustments:
            logger.warning("No conformal fit for variable '%s'; returning raw bounds.", var)
            return q_lo, q_hi

        q_hat = self.adjustments[var]
        if self.n_strata == 1 or len(q_hat) == 1:
            return q_lo - q_hat[0], q_hi + q_hat[0]

        mid = 0.5 * (q_lo + q_hi)
        edges = self.strata_edges[var]
        idx = np.digitize(mid, edges)
        adj = q_hat[np.clip(idx, 0, len(q_hat) - 1)]
        return q_lo - adj, q_hi + adj

    # --------------------------------------------------------------------- #
    #  Persistence                                                          #
    # --------------------------------------------------------------------- #
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "n_strata": self.n_strata,
            "adjustments": {k: v.tolist() for k, v in self.adjustments.items()},
            "strata_edges": {k: v.tolist() for k, v in self.strata_edges.items()},
        }
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ConformalCalibrator":
        payload = json.loads(Path(path).read_text())
        return cls(
            alpha=payload["alpha"],
            n_strata=payload["n_strata"],
            adjustments={k: np.asarray(v, dtype=np.float32) for k, v in payload["adjustments"].items()},
            strata_edges={k: np.asarray(v, dtype=np.float32) for k, v in payload["strata_edges"].items()},
        )

    # --------------------------------------------------------------------- #
    #  Diagnostics                                                          #
    # --------------------------------------------------------------------- #
    def empirical_coverage(
        self,
        var: str,
        y_true: np.ndarray,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
    ) -> float:
        """Return the fraction of ``y_true`` inside the calibrated interval."""
        lo, hi = self.apply(var, q_lo, q_hi)
        inside = (y_true >= lo) & (y_true <= hi)
        return float(np.mean(inside))
