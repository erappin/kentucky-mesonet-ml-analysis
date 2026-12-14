#!/usr/bin/env python
"""
Smoke test: import every module, verify the public API surface, and
report which optional heavy dependencies are present.

Run from the repository root:

    python verify_install.py

Exit code is 0 if the import graph resolves and the public classes/
functions all exist. Missing third-party dependencies are reported but
do not cause a non-zero exit (you may not have installed the full
environment yet).
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

# Public surface: (module, attribute) pairs that production code imports.
SURFACE = [
    ("src.data.mesonet_loader",       "MesonetLoader"),
    ("src.data.satellite_loader",     "CovariateStack"),
    ("src.features.feature_engineering", "build_feature_block"),
    ("src.features.feature_engineering", "build_neighbor_index"),
    ("src.features.feature_engineering", "NeighborIndex"),
    ("src.models.gradient_boosting",  "GradientBoostingModels"),
    ("src.models.attention_unet",     "AttentionUNet"),
    ("src.models.attention_unet",     "physical_output_head"),
    ("src.models.diffusion",          "DiffusionUNet"),
    ("src.models.diffusion",          "EDMConfig"),
    ("src.models.diffusion",          "sample_ensemble"),
    ("src.models.diffusion",          "edm_loss"),
    ("src.models.ensemble",           "RidgeStacker"),
    ("src.models.ensemble",           "stacked_field"),
    ("src.models.ensemble",           "diffusion_uncertainty"),
    ("src.training.trainer",          "UNetTrainer"),
    ("src.training.trainer",          "DiffusionTrainer"),
    ("src.inference.interpolate",     "InferenceRunner"),
    ("src.inference.interpolate",     "run_inference"),
    ("src.evaluation.metrics",        "run_full_evaluation"),
    ("src.utils.grid",                "GridSpec"),
    ("src.utils.grid",                "build_time_index"),
    ("src.utils.metal_utils",         "configure_metal_environment"),
    ("src.utils.metal_utils",         "get_device"),
    ("src.imputation.gap_detection",  "classify_gaps"),
    ("src.imputation.csdi",           "CSDIConfig"),
    ("src.imputation.csdi",           "CSDINet"),
    ("src.imputation.conformal",      "ConformalCalibrator"),
    ("src.imputation.projection",     "dykstra_project"),
    ("src.imputation.strategies",     "fill_short_gaps"),
    ("src.imputation.runner",         "ImputationRunner"),
    ("src.imputation.training",       "CSDITrainer"),
]

OPTIONAL_DEPS = [
    "polars", "torch", "lightgbm", "xarray", "zarr", "rioxarray",
    "pyproj", "scipy", "sklearn", "joblib", "omegaconf", "typer",
    "herbie", "goes2go", "mlx",
]


def check_imports() -> int:
    missing: list[str] = []
    for mod_name, attr in SURFACE:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as e:
            # A missing third-party dependency may make a module
            # unimportable even though its source is correct. Print the
            # cause but report it separately from a true API miss.
            print(f"  CANNOT IMPORT {mod_name}: {e}")
            missing.append(f"{mod_name}.{attr} (module unimportable: {e})")
            continue
        if not hasattr(mod, attr):
            print(f"  MISSING       {mod_name}.{attr}")
            missing.append(f"{mod_name}.{attr}")
        else:
            print(f"  OK            {mod_name}.{attr}")
    return missing


def check_optional() -> None:
    print("\nOptional third-party packages:")
    for name in OPTIONAL_DEPS:
        try:
            mod = importlib.import_module(name)
            v = getattr(mod, "__version__", "?")
            print(f"  {name:18s} {v}")
        except ImportError:
            print(f"  {name:18s} NOT INSTALLED")


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} from {sys.executable}")
    print(f"Repo root: {REPO_ROOT}")
    print("\nPublic API surface:")
    missing = check_imports()
    check_optional()
    print()
    if missing:
        print(f"FAILED: {len(missing)} surface items missing or unimportable.")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)
    print("PASSED: all public API names resolve.")
    sys.exit(0)
