#!/usr/bin/env bash
# =====================================================================
# run_diffusion_verdict.sh
# ---------------------------------------------------------------------
# VERDICT-FIRST run: the single question that decides B2's fate is whether
# the masked-residual diffusion member EARNS WEIGHT in the 3-member stacker.
# Full-dense predict is intractable at current latency (~270 s/analysis-hour
# => ~13 days/year). So this gets the answer fast with a STRIDED, reduced-step
# predict that still yields ~25k station-hours/year -- ample for a ridge.
#
# Plan:
#   0. quality smoke at n-steps=16  (confirm reduced steps keep echo/RMSE sane)
#   1. strided predict 2024  (stride 24, n-steps 16)  -> stacker FIT year
#   2. strided predict 2025  (stride 24, n-steps 16)  -> stacker TEST year
#   3. three-member ridge stacker (lgbm + hrrr + diffusion) -> READ THE WEIGHT
#
# Sizing: stride 24 -> ~365 hours/yr, ~25k rows/yr, ~14 wall-hr/yr (both GPUs).
# Both years ~= overnight. The stacker inner-joins, so the strided diffusion set
# simply restricts the common rows -- a valid (smaller) 3-member fit.
#
# Mirrors run_lightgbm_b1.sh discipline: tmux, env guard, checkpoint guard,
# stop-on-fail, resumable (skip a year whose parquet exists), timestamped log.
#
# Usage:
#   bash scripts/run_diffusion_verdict.sh        # launches the tmux session
#   tmux attach -t diff_verdict                  # watch
#   tmux kill-session -t diff_verdict            # stop
# =====================================================================
set -euo pipefail

SESSION="diff_verdict"
VAR="air_temperature"
STRIDE=24
NSTEPS=16
NENS=8
CHUNK=24
ROOT="$HOME/mesonet_interpolation"
REPORTS="$ROOT/outputs/reports"
LOGDIR="$ROOT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOGDIR/diff_verdict_${STAMP}.log"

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
mkdir -p "$LOGDIR" "$REPORTS"
cd "$ROOT"

# ---- env guard (stale (base) has burned us before) ----
if [[ "${CONDA_DEFAULT_ENV:-}" != "mesonet-interp" ]]; then
  echo "ERROR: conda env is '${CONDA_DEFAULT_ENV:-none}', not mesonet-interp."
  echo "Run:  conda activate mesonet-interp   then re-launch."
  exit 2
fi

# ---- checkpoint guard ----
CKPT="$ROOT/checkpoints/diffusion_${VAR}_final3yr.pt"
[[ -f "$CKPT" ]] || { echo "ERROR: missing checkpoint $CKPT (train the residual member first)."; exit 2; }

echo "============================================================"
echo " B2 VERDICT run -- $VAR | stride=$STRIDE n-steps=$NSTEPS n-ens=$NENS"
echo " started $(date)  | env=$CONDA_DEFAULT_ENV"
echo "============================================================"

run () { echo; echo ">>> $*"; echo ">>> $(date)"; "$@"; }

# ---- step 0: quality smoke at reduced steps (gate the long run) ----
echo
echo ">>> [0] quality smoke at n-steps=$NSTEPS -- confirm echo/RMSE still sane"
run torchrun --standalone --nproc_per_node=2 scripts/predict_diffusion_loo.py \
    --variable "$VAR" --use-hrrr --year 2025 --n-ensemble "$NENS" \
    --n-steps "$NSTEPS" --chunk "$CHUNK" --smoke
echo ">>> Inspect the smoke ECHO TEST (expect corr ~0.80-0.85, NOT ~0.998) and"
echo ">>> POINT METRIC (expect RMSE ~0.40) above. They should match the 32-step run."
echo ">>> Continuing to the full strided predict in 10s (Ctrl-C now to abort)..."
sleep 10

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
echo " READ THE VERDICT in the stacker block above:"
echo "   * diffusion WEIGHT  -- meaningful (not ~0) => the member earns its place"
echo "   * 3-member ensemble RMSE vs the 2-member 0.753 => did it improve the blend?"
echo " If it earns weight: invest in latency (n-steps/NE/compile) + train the other 8."
echo " If ~0 weight:        ship the 2-member paper; diffusion -> paper 2."
echo "============================================================"
