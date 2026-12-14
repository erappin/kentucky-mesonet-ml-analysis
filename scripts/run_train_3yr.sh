#!/usr/bin/env bash
# ============================================================================
# FINAL 3-YEAR TRAINING PACKAGE  (the publication models)
# ============================================================================
# Trains every base-model variable on 2021-2023, validating (checkpoint-select)
# on 2024, for BOTH the baseline (13ch) and HRRR (23ch) feature stacks. Runs in
# one detached tmux session. RESUMABLE: each (variable, model) writes a done-
# marker on clean completion and is skipped on restart, so a crash costs at
# most one model's training time, not the whole multi-day run.
#
# Prerequisites handled here:
#   * Code fixes installed (pressure/solar/wind/quantile)  -> hard preflight.
#   * Baseline models need NO HRRR (stations+terrain span 2021-2025) -> always run.
#   * HRRR models need the HRRR cube to cover 2021-2024     -> gated per-run;
#     if coverage <99%, HRRR trainings are SKIPPED (not failed) and reported,
#     so you can let the 2021-2022 fetch finish and rerun to fill them in.
#
# Usage:
#   bash scripts/run_train_3yr.sh                 # launch detached
#   bash scripts/run_train_3yr.sh --baseline-only # skip all HRRR models
#   bash scripts/run_train_3yr.sh --status        # show what's done / pending
#   tmux attach -t train3yr                       # watch (Ctrl-b then d)
#
# Checkpoints: checkpoints/unet_<var>_final3yr_{base,hrrr}.pt
# Logs:        logs/final3yr_<var>_train_{base,hrrr}.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="train3yr"
BASELINE_ONLY=0
[[ "${1:-}" == "--baseline-only" ]] && BASELINE_ONLY=1

marker() { echo "$DONE_DIR/train_${1}_${2}.done"; }   # var, model

# ---- --status: report progress and exit ----
if [[ "${1:-}" == "--status" ]]; then
  echo "Final 3-year training status (tag=$TAG):"
  printf "  %-22s %-10s %-10s\n" "variable" "base" "hrrr"
  for V in "${VARIABLES[@]}"; do
    b=$([[ -f "$(marker "$V" base)" ]] && echo done || echo PENDING)
    h=$([[ -f "$(marker "$V" hrrr)" ]] && echo done || echo PENDING)
    printf "  %-22s %-10s %-10s\n" "$V" "$b" "$h"
  done
  exit 0
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"
  echo "Status:"; bash "$HERE/run_train_3yr.sh" --status
  exit 1
fi

# ---- preflight: code must be installed ----
echo "Preflight: verifying code fixes are installed..."
if ! verify_code_present; then
  echo "ABORT: required code fixes are not all present (see MISSING lines above)."
  echo "       Install the updated tile_dataset.py / quantile.py / drivers first."
  exit 2
fi
echo "  code OK."

# ---- preflight: HRRR coverage for train(2021-2023)+val(2024) = 2021-2024 ----
HRRR_OK=1
if [[ $BASELINE_ONLY -eq 0 ]]; then
  echo "Preflight: checking HRRR coverage for 2021-2024 (train+val)..."
  if hrrr_coverage 2021-01-01 2025-01-01; then
    echo "  HRRR coverage OK -> HRRR models will train."
  else
    HRRR_OK=0
    echo "  HRRR coverage INCOMPLETE -> HRRR models will be SKIPPED this run."
    echo "  (Let the 2021-2022 fetch finish, then rerun to fill in the HRRR models.)"
  fi
fi

# ---- build the sequential training plan ----
PLAN=""
add_step() {  # var, model, extra_flags
  local V="$1" M="$2" EXTRA="${3:-}"
  local mk; mk="$(marker "$V" "$M")"
  local ck="$CKPT_DIR/unet_${V}_${TAG}_${M}.pt"
  local lg="$LOG_DIR/final3yr_${V}_train_${M}.log"
  PLAN+='
if [[ -f "'"$mk"'" ]]; then
  echo "[skip] '"$V"' '"$M"' already done."
else
  echo "==== TRAIN '"$V"' ['"$M"'] 2021-2023  $(date) ===="
  '"$TORCHRUN"' scripts/train_unet_ddp.py --variable '"$V"' --tag '"$TAG"'_'"$M"' '"$EXTRA"' \
    --workers '"$WORKERS"' --epochs '"$EPOCHS"' --per-gpu-batch '"$PER_GPU_BATCH"' \
    --samples-per-epoch '"$SAMPLES_PER_EPOCH"' \
    --train-start '"$TRAIN_START"' --train-end '"$TRAIN_END"' \
    --val-start '"$VAL_START"' --val-end '"$VAL_END"' \
    2>&1 | tee '"$lg"'
  if [[ -f "'"$ck"'" ]]; then touch "'"$mk"'"; echo "[done] '"$V"' '"$M"'"; \
  else echo "[FAIL] '"$V"' '"$M"' produced no checkpoint"; exit 1; fi
fi'
}

for V in "${VARIABLES[@]}"; do
  add_step "$V" base ""
  if [[ $BASELINE_ONLY -eq 0 && $HRRR_OK -eq 1 ]]; then
    add_step "$V" hrrr "--use-hrrr"
  fi
done

N_BASE=${#VARIABLES[@]}
N_HRRR=$([[ $BASELINE_ONLY -eq 0 && $HRRR_OK -eq 1 ]] && echo ${#VARIABLES[@]} || echo 0)
N_TOTAL=$((N_BASE + N_HRRR))

read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "######## FINAL 3-YEAR TRAINING START \$(date) ########"
echo "variables: ${VARIABLES[*]}"
echo "models to train this run: $N_TOTAL  (base: $N_BASE, hrrr: $N_HRRR)"
$PLAN
echo "######## FINAL 3-YEAR TRAINING DONE \$(date) ########"
bash "$HERE/run_train_3yr.sh" --status
echo
echo "Next: when HRRR models are filled in and the 2025 HRRR fetch is complete,"
echo "run the evaluation package:  bash scripts/run_eval_3yr.sh"
EOF

RUNFILE="$LOG_DIR/.train3yr_plan.sh"
printf '%s\n' "$SEQ" > "$RUNFILE"
chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(training finished - press enter to close)'; read"

echo "Launched final 3-year training in tmux session '$SESSION'."
echo "  Models this run: $N_TOTAL (base:$N_BASE hrrr:$N_HRRR)"
[[ $HRRR_OK -eq 0 && $BASELINE_ONLY -eq 0 ]] && \
  echo "  NOTE: HRRR models skipped (cube <99% for 2021-2024); rerun after the fetch completes."
echo "  Watch:   tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Status:  bash scripts/run_train_3yr.sh --status"
echo "  Tail:    tail -f logs/final3yr_air_temperature_train_base.log"
echo "  Kill:    tmux kill-session -t $SESSION"
echo ""
echo "Resumable: rerun this script any time; completed (variable,model) pairs are skipped."
echo "Est. ~2-3h per model on the dual A6000 (DDP, 3-year data); ~$((N_TOTAL*3))h rough upper bound."
echo "The 2021-2022 and 2025 HRRR fetches can run in parallel (CPU/network)."
