#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Setup helper for the Kentucky Mesonet interpolation pipeline.
#
# Intended target: Apple Silicon (M-series) macOS with miniforge/mambaforge.
# Run from the repository root:
#     bash scripts/setup_environment.sh
#
# What this does:
#   1. Verifies that a conda-like CLI is on the PATH.
#   2. Creates (or updates) the `mesonet-interp` environment from environment.yml.
#   3. Pins MLX to the latest tagged release via pip (MLX is not on conda-forge).
#   4. Writes a frozen lockfile via `conda-lock` for reproducibility.
#   5. Prints a sanity report on PyTorch MPS availability.
# ---------------------------------------------------------------------------

set -euo pipefail

ENV_NAME="mesonet-interp"
ENV_FILE="environment.yml"
LOCK_FILE="conda-lock.yml"

# --------------------------------------------------------------------------- #
#  Pre-flight                                                                 #
# --------------------------------------------------------------------------- #
if ! command -v mamba >/dev/null 2>&1 && ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: Neither 'mamba' nor 'conda' is on PATH."
    echo "Install miniforge from https://github.com/conda-forge/miniforge first."
    exit 1
fi

# Prefer mamba (faster solver) when available.
if command -v mamba >/dev/null 2>&1; then
    SOLVER="mamba"
else
    SOLVER="conda"
fi
echo "Using solver: ${SOLVER}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "WARNING: This pipeline is tuned for Apple Silicon (arm64 macOS)."
    echo "         It will still install on other platforms, but Metal/MPS"
    echo "         features and MLX will be unavailable."
fi

# --------------------------------------------------------------------------- #
#  Environment create / update                                                #
# --------------------------------------------------------------------------- #
if ${SOLVER} env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Updating existing environment '${ENV_NAME}'..."
    ${SOLVER} env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
else
    echo "Creating new environment '${ENV_NAME}'..."
    ${SOLVER} env create -n "${ENV_NAME}" -f "${ENV_FILE}"
fi

# Activate for the remainder of the script.
# shellcheck disable=SC1091
source "$(${SOLVER} info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# --------------------------------------------------------------------------- #
#  MLX (Apple's array framework) — pip only                                   #
# --------------------------------------------------------------------------- #
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
    echo "Installing MLX..."
    pip install --upgrade mlx mlx-data
else
    echo "Skipping MLX install (not on Apple Silicon)."
fi

# --------------------------------------------------------------------------- #
#  Lockfile generation                                                        #
# --------------------------------------------------------------------------- #
if command -v conda-lock >/dev/null 2>&1; then
    echo "Generating ${LOCK_FILE}..."
    conda-lock -f "${ENV_FILE}" -p osx-arm64 -p linux-64 --lockfile "${LOCK_FILE}"
else
    echo "Skipping lockfile generation (install conda-lock to enable)."
fi

# --------------------------------------------------------------------------- #
#  Sanity check                                                               #
# --------------------------------------------------------------------------- #
echo ""
echo "============================================================"
echo " Sanity report"
echo "============================================================"
python - <<'PY'
import platform, sys
print(f"Python   : {sys.version.split()[0]} ({platform.machine()})")

try:
    import torch
    print(f"PyTorch  : {torch.__version__}")
    print(f"MPS avail: {torch.backends.mps.is_available()}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
except Exception as e:
    print(f"PyTorch  : NOT INSTALLED ({e})")

try:
    import mlx.core as mx
    a = mx.array([1, 2, 3])
    print(f"MLX      : {mx.__version__} (test array sum={int(a.sum())})")
except Exception:
    print("MLX      : not installed (expected off Apple Silicon)")

for pkg in ["lightgbm", "xarray", "zarr", "rioxarray", "herbie", "goes2go"]:
    try:
        mod = __import__(pkg)
        print(f"{pkg:9s}: {getattr(mod, '__version__', '?')}")
    except ImportError:
        print(f"{pkg:9s}: NOT INSTALLED")
PY

echo ""
echo "Environment '${ENV_NAME}' is ready."
echo "Activate it with:    conda activate ${ENV_NAME}"
