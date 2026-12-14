#!/usr/bin/env bash
# =====================================================================
# run_diffusion_verdict_pressure.sh
# ---------------------------------------------------------------------
# AIR-TIGHT second-variable verdict for the diffusion member.
#
# air_temperature gave the diffusion member NEGATIVE stacker weight (-0.106);
# the 3-member 2025 RMSE (0.801) did NOT beat the 2-member (0.753). Before
# closing B2, test the variable MOST favorable to a new member:
# station_pressure -- the one var where the U-Net BEAT LightGBM and the
# two-member ensemble gain was largest (8.4%). If diffusion cannot earn weight
# even here, setting it aside for paper 1 is air-tight.
#
# Unlike the air_temperature run, the diffusion member is NOT yet trained for
# pressure, so this script does the full chain:
#   0. train masked-residual diffusion for station_pressure (smoke-gated)
#   1. strided predict 2024 (stacker FIT year)
#   2. strided predict 2025 (stacker TEST year)
#   3. three-member ridge stacker -> READ THE WEIGHT
#
# Mirrors the project discipline: tmux self-wrap, env guard (MINIFORGE conda),
# checkpoint/parquet guards, stop-on-fail, resumable, timestamped log.
#
# Usage:
#   bash scripts/run_diffusion_verdict_pressure.sh
#   tmux attach -t diff_pressure
# =====================================================================
set -euo pipefail

SESSION="diff_pressure"
VAR="station_pressure"
EPOCHS=60
PGBATCH=4
STRIDE=24
NSTEPS=16
NENS=8
CHUNK=24
ROOT="$HOME/mesonet_interpolation"
REPORTS="$ROOT/outputs/reports"
CKPT_DIR="$ROOT/checkpoints"
LOGDIR="$ROOT/logs"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOGDIR/diff_pressure_${STAMP}.log"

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
mkdir -p "$LOGDIR" "$REPORTS" "$CKPT_DIR"

# ---- activate via MINIFORGE explicitly (Intel oneAPI conda on PATH would
#      mis-resolve `conda run -n`; source miniforge then activate is reliable).
#      set +u around activate: the env's MKL activation hook
#      (libblas_mkl_activate.sh) references an unbound MKL_INTERFACE_LAYER, which
#      under `set -u` is fatal -- relax it just for the activation, then restore. ----
if [[ -f "$MINIFORGE" ]]; then
  source "$MINIFORGE"
  set +u
  conda activate mesonet-interp
  set -u
fi
cd "$ROOT"

# ---- env guard ----
if [[ "${CONDA_DEFAULT_ENV:-}" != "mesonet-interp" ]]; then
  echo "ERROR: conda env is '${CONDA_DEFAULT_ENV:-none}', not mesonet-interp."
  echo "Expected miniforge at $MINIFORGE. Activate manually and re-launch."
  exit 2
fi
echo "============================================================"
echo " B2 second-variable VERDICT -- $VAR"
echo " stride=$STRIDE n-steps=$NSTEPS n-ens=$NENS | epochs=$EPOCHS"
echo " started $(date)  | env=$CONDA_DEFAULT_ENV"
echo "============================================================"

run () { echo; echo ">>> $*"; echo ">>> $(date)"; "$@"; }

CKPT="$CKPT_DIR/diffusion_${VAR}_final3yr.pt"

# ---- step 0: train masked-residual diffusion for pressure (skip if ckpt exists) ----
if [[ -f "$CKPT" ]]; then
  echo ">>> [skip] checkpoint exists: $(basename "$CKPT")"
else
  echo ">>> [0a] training smoke (gate before the full 60-epoch run)"
  run python scripts/train_diffusion_ddp.py --variable "$VAR" --use-hrrr \
      --epochs 2 --samples-per-epoch 1024 --smoke
  echo ">>> training smoke done -- if it printed SMOKE PASS, continuing to full train in 10s"
  sleep 10
  echo ">>> [0b] full masked-residual train ($EPOCHS epochs, both GPUs)"
  run torchrun --standalone --nproc_per_node=2 scripts/train_diffusion_ddp.py \
      --variable "$VAR" --use-hrrr --epochs "$EPOCHS" --per-gpu-batch "$PGBATCH"
fi

# ---- strided predict, both years (resumable) ----
predict_year () {
  local YR="$1"
  local OUT="$REPORTS/preds_${VAR}_${YR}-01-01_$((YR+1))-01-01_diffusion.parquet"
  if [[ -f "$OUT" ]]; then
    echo ">>> [skip] $YR diffusion parquet exists: $(basename "$OUT")"; return 0
  fi
  run torchrun --standalone --nproc_per_node=2 scripts/predict_diffusion_loo.py \
      --variable "$VAR" --use-hrrr --year "$YR" --n-ensemble "$NENS" \
      --n-steps "$NSTEPS" --stride "$STRIDE" --chunk "$CHUNK"
}

echo
echo ">>> [1] strided predict 2024 (stacker FIT year)"
predict_year 2024
echo
echo ">>> [2] strided predict 2025 (stacker TEST year)"
predict_year 2025

# ---- step 3: three-member stacker -> the verdict ----
echo
echo ">>> [3] three-member ridge stacker (lgbm + hrrr + diffusion)"
run python scripts/ridge_stacker.py --variable "$VAR" \
    --members lgbm hrrr diffusion --write

echo
echo "============================================================"
echo " DONE $(date)"
echo " READ THE VERDICT (station_pressure -- the most favorable variable):"
echo "   * diffusion WEIGHT  -- if STILL ~0 or negative here, where the U-Net"
echo "     beats LightGBM and the 2-member gain was largest (8.4%), then the"
echo "     member earns no place anywhere => ship the 2-member paper, air-tight."
echo "   * 3-member ensemble 2025 RMSE vs the 2-member station_pressure 0.780."
echo "============================================================"
