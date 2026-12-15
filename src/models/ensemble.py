"""
ensemble.py
===========

Level-1 stacker that combines the predictions of LightGBM, the
Attention U-Net, and the Diffusion Model into the final field.

We use ridge regression with context features (hour, season, elevation,
NLCD class). The regularization strength is chosen by cross-validation
on the 2024 validation year, separately for each target variable. The
stacker is fit on station-hold-out residuals so that the weights are
calibrated to the actual interpolation skill rather than to in-sample
fit.

Why ridge rather than something fancier:
* The level-0 models already encode every non-linearity that matters.
* With three inputs plus a handful of context features, anything
  deeper overfits in our cross-validation.
* Ridge weights are inspectable and give us a clean answer to "which
  model is doing what" by season and regime.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

log = logging.getLogger(__name__)


@dataclass
class StackerConfig:
    alpha_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
    context_features: tuple[str, ...] = ("hour", "season", "elevation", "nlcd_class")


class Stacker:
    """One ridge regressor per variable, with shared context features."""

    def __init__(self, variable: str, cfg: StackerConfig):
        self.variable = variable
        self.cfg = cfg
        # numeric: gbm, unet, diffusion, hour, elevation
        # categorical: season (one-hot), nlcd_class (one-hot)
        num_features = ["gbm", "unet", "diffusion", "hour", "elevation"]
        cat_features = ["season", "nlcd_class"]
        self.pipe = Pipeline([
            ("ct", ColumnTransformer([
                ("num", StandardScaler(with_mean=False), num_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ])),
            ("ridge", RidgeCV(alphas=cfg.alpha_grid, fit_intercept=True)),
        ])
        self._fitted = False

    def fit(self, df, y: np.ndarray) -> "Stacker":
        """`df` is a pandas DataFrame with columns gbm, unet, diffusion,
        hour, season, elevation, nlcd_class. `y` is the held-out station
        observation at the corresponding (time, cell)."""
        self.pipe.fit(df, y)
        self._fitted = True
        ridge = self.pipe.named_steps["ridge"]
        log.info("[%s] stacker fitted; alpha=%.4g  coefs=%s",
                 self.variable, ridge.alpha_,
                 dict(zip(
                     self.pipe.named_steps["ct"].get_feature_names_out(),
                     np.round(ridge.coef_, 3))))
        return self

    def predict(self, df) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"Stacker for {self.variable} not fitted")
        return self.pipe.predict(df).astype(np.float32)

    # ----- persistence ---------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, path / f"{self.variable}_stacker.joblib")

    @classmethod
    def load(cls, variable: str, path: Path, cfg: StackerConfig | None = None) -> "Stacker":
        s = cls(variable, cfg or StackerConfig())
        s.pipe = joblib.load(Path(path) / f"{variable}_stacker.joblib")
        s._fitted = True
        return s


# ---------------------------------------------------------------------
# Per-cell stacking with optional uncertainty propagation
# ---------------------------------------------------------------------

def stacked_field(
    gbm_field: np.ndarray,           # (H, W)
    unet_field: np.ndarray,          # (H, W)
    diff_field: np.ndarray,          # (H, W) deterministic mean of the diffusion ensemble
    context: dict,                   # scalars: hour, season; arrays (H, W): elevation, nlcd_class
    stacker: Stacker,
) -> np.ndarray:
    """Apply a fitted stacker over the full grid."""
    import pandas as pd
    H, W = gbm_field.shape
    df = pd.DataFrame({
        "gbm":       gbm_field.ravel(),
        "unet":      unet_field.ravel(),
        "diffusion": diff_field.ravel(),
        "hour":      np.full(H * W, context["hour"], np.float32),
        "elevation": context["elevation"].ravel(),
        "season":    np.full(H * W, context["season"]),
        "nlcd_class": context["nlcd_class"].ravel(),
    })
    return stacker.predict(df).reshape(H, W)


def diffusion_uncertainty(
    samples: np.ndarray,             # (S, H, W) diffusion ensemble
) -> dict[str, np.ndarray]:
    """Summary statistics from the diffusion sample ensemble."""
    return {
        "mean": samples.mean(axis=0),
        "std":  samples.std(axis=0),
        "p10":  np.quantile(samples, 0.10, axis=0),
        "p50":  np.quantile(samples, 0.50, axis=0),
        "p90":  np.quantile(samples, 0.90, axis=0),
    }


# ---------------------------------------------------------------------
#  RidgeStacker — public API expected by interpolate.py and run_pipeline.py
# ---------------------------------------------------------------------


class RidgeStacker:
    """Ridge-regression meta-learner across {GBM, U-Net, Diffusion} predictions.

    One Ridge model per target variable, fit on validation-year
    residuals. Context features (hour, season, elevation, NLCD class)
    are one-hot encoded and concatenated to the three level-0
    predictions before fitting.
    """

    def __init__(self, alphas: tuple = (0.01, 0.1, 1.0, 10.0, 100.0)):
        self.alphas = alphas
        self.models: dict[str, Pipeline] = {}

    @classmethod
    def from_config(cls, cfg) -> "RidgeStacker":
        alphas = tuple(getattr(cfg.models, "stacker", {}).get(
            "alphas", (0.01, 0.1, 1.0, 10.0, 100.0)))
        return cls(alphas=alphas)

    # ------------------------------------------------------------------ #
    #  Training                                                          #
    # ------------------------------------------------------------------ #
    def fit_from_validation(self, cfg) -> None:
        """Build the per-variable Ridge models from validation-year data.

        Reads cached level-0 predictions for 2024, stacks against the
        held-out station observations, and stores one RidgeCV per
        target variable. The expensive part — generating those
        predictions — is handled by the inference runner in a separate
        pass that this method assumes has already run.
        """
        cache_dir = Path(cfg.paths.checkpoints) / "stacker_inputs"
        if not cache_dir.exists():
            raise FileNotFoundError(
                f"Stacker input cache not found at {cache_dir}. Run the "
                f"inference runner on the validation year first with the "
                f"--cache-stacker-inputs flag."
            )
        log.info("Fitting ridge stacker from %s", cache_dir)
        for var in cfg.variables:
            data = joblib.load(cache_dir / f"{var.name}.joblib")
            X = data["X"]              # (n, 3 + context_dim)
            y = data["y"]              # (n,)
            pipe = self._build_pipeline(data["context_cols"])
            pipe.fit(X, y)
            self.models[var.name] = pipe
            log.info("  fit %s on n=%d, best_alpha=%s", var.name, len(y),
                     pipe.named_steps["ridge"].alpha_)

    def _build_pipeline(self, context_cols: list[str]) -> Pipeline:
        """Numeric scaling + one-hot encoding of categorical context."""
        num_cols = ["gbm", "unet", "diffusion", "hour", "elevation"]
        cat_cols = [c for c in context_cols if c not in num_cols]
        pre = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        return Pipeline([
            ("pre", pre),
            ("ridge", RidgeCV(alphas=self.alphas)),
        ])

    # ------------------------------------------------------------------ #
    #  Inference                                                         #
    # ------------------------------------------------------------------ #
    def predict(self, variable: str, X) -> np.ndarray:
        if variable not in self.models:
            raise KeyError(f"No stacker for variable '{variable}'.")
        return self.models[variable].predict(X)

    # ------------------------------------------------------------------ #
    #  Persistence                                                       #
    # ------------------------------------------------------------------ #
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"alphas": self.alphas, "models": self.models}, path)
        log.info("Saved RidgeStacker to %s", path)

    @classmethod
    def load(cls, path) -> "RidgeStacker":
        payload = joblib.load(path)
        obj = cls(alphas=payload["alphas"])
        obj.models = payload["models"]
        return obj
