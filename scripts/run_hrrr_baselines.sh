#!/usr/bin/env bash
# =====================================================================
# run_hrrr_baselines.sh
# ---------------------------------------------------------------------
# Classical HRRR baselines (nearest-neighbor + optimal interpolation),
# LOO-evaluated, one CSV per variable, for the paper's baseline table.
# CPU-only and fast-ish, but full-dense over two years is long enough
# to want detachment (and a dropped SSH session killed a run before).
#
# Variables: temperature dewpoint pressure solar_radiation wind_speed
#            precipitation(obs-only: no HRRR field in the cube)
#
# Mirrors project discipline: tmux self-wrap, MINIFORGE activation with
# the set -u / MKL-hook workaround, stop-on-fail, timestamped log.
#
# Usage:
#   bash scripts/run_hrrr_baselines.sh
#   tmux attach -t hrrr_base
# =====================================================================
set -euo pipefail

SESSION="hrrr_base"
ROOT="$HOME/mesonet_interpolation"
LOGDIR="$ROOT/logs"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOGDIR/hrrr_baselines_${STAMP}.log"

# variables + years (edit here if you want a subset)
VARIABLES="temperature dewpoint pressure solar_radiation wind_speed precipitation"
YEARS="2024 2025"
# OI hyperparameters (per-variable tuning can come later; these are sane defaults)
LENGTH_SCALE=60000      # metres
OBS_ERR_VAR=0.5
BG_VAR=2.0

# ---- relaunch self inside tmux if not already there ----
if [[ -z "${TMUX:-}" ]]; then
  command -v tmux >/dev/null || { echo "tmux not installed"; exit 1; }
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session '$SESSION' already exists. Attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "Launching tmux session '$SESSION' (log: $LOG)"
  tmux new-session -d -s "$SESSION" "bash '$0' --inside 2>&1 | tee '$LOG'"
  echo "Attach with:  tmux attach -t $SESSION"
  exit 0
fi

# =====================================================================
#  Inside the session
# =====================================================================
mkdir -p "$LOGDIR"

# ---- activate via MINIFORGE (Intel oneAPI conda on PATH mis-resolves -n;
#      set +u around activate: MKL hook references unbound MKL_INTERFACE_LAYER) ----
if [[ -f "$MINIFORGE" ]]; then
  source "$MINIFORGE"
  set +u
  conda activate mesonet-interp
  set -u
fi
cd "$ROOT"

if [[ "${CONDA_DEFAULT_ENV:-}" != "mesonet-interp" ]]; then
  echo "ERROR: conda env is '${CONDA_DEFAULT_ENV:-none}', not mesonet-interp."
  exit 2
fi

echo "============================================================"
echo " HRRR classical baselines (NN + OI)"
echo " variables: $VARIABLES"
echo " years: $YEARS  | OI L=${LENGTH_SCALE}m R=${OBS_ERR_VAR} B=${BG_VAR}"
echo " started $(date)  | env=$CONDA_DEFAULT_ENV"
echo "============================================================"

python scripts/hrrr_baselines.py \
    --years $YEARS \
    --variables $VARIABLES \
    --length-scale "$LENGTH_SCALE" \
    --obs-err-var "$OBS_ERR_VAR" \
    --bg-var "$BG_VAR"

echo
echo "============================================================"
echo " DONE $(date)"
echo " CSVs in outputs/reports/baseline_<var>_2024-2025.csv"
echo " Each prints NN and OI RMSE/bias/bias-free per variable above."
echo " These populate the paper's baseline-comparison table (alongside IDW)."
echo " NOTE: precipitation is OBS-ONLY (no HRRR precip field) -- caption it."
echo "============================================================"
