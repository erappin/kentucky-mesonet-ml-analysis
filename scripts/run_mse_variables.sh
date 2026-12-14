#!/usr/bin/env bash
# MSE-variable batch (Tier 1 + pressure-residual fix enforced):
# for each of station_pressure, relative_humidity, solar_radiation ->
# train baseline (13ch) + HRRR (23ch) on 2023, evaluate both on 2024 (quick
# seasonal). Runs sequentially in one detached tmux session.
#
# This script ENFORCES the pressure-residual Pa->hPa fix via a preflight check
# (it aborts if tile_dataset.py lacks the fix), so options 1 and 2 are combined:
# the fix is guaranteed in place before pressure trains. dew_point +
# air_temperature are already done.
#
# Usage:
#   bash scripts/run_mse_variables.sh        # launch detached
#   tmux attach -t msevars                   # watch (Ctrl-b then d to detach)
#
# Logs: logs/pathB_<variable>_{train_base,train_hrrr,eval_base_quick,eval_hrrr_quick}.log

set -euo pipefail

SESSION="msevars"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"

VARIABLES=(station_pressure relative_humidity solar_radiation)

TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"

mkdir -p "$ROOT/logs"
cd "$ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"
  echo "Or kill it first: tmux kill-session -t $SESSION"
  exit 1
fi

# --- preflight: confirm the pressure-residual Pa->hPa fix is in tile_dataset.py.
# station_pressure's IDW-residual channel is garbage without it (HRRR sp is Pa
# ~101000 vs station P_sta hPa ~990). Abort rather than train pressure on a
# broken residual. The fix is the 'sp' branch dividing by 100.0.
TDS="$ROOT/src/data/tile_dataset.py"
if [[ ! -f "$TDS" ]]; then
  echo "ERROR: $TDS not found."; exit 2
fi
if ! grep -q 'phys = phys / 100.0' "$TDS"; then
  echo "ERROR: pressure-residual fix (Pa->hPa) NOT found in tile_dataset.py."
  echo "       Expected a line 'phys = phys / 100.0' in the 'sp' branch of _hrrr_tile."
  echo "       Install the updated tile_dataset.py before running this batch."
  exit 3
fi
echo "Preflight OK: pressure-residual Pa->hPa fix is present."

# build the full sequential command for all variables
SEQ='set -e
cd "'"$ROOT"'"
echo "==== MSE-VARIABLE BATCH START $(date) ===="'

step=1
total=$(( ${#VARIABLES[@]} * 4 ))
for V in "${VARIABLES[@]}"; do
  TRAIN="--variable $V --workers 8 --epochs 80 --per-gpu-batch 8 --samples-per-epoch 4000 \
    --train-start $TRAIN_START --train-end $TRAIN_END --val-start $VAL_START --val-end $VAL_END"
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train baseline (13ch) ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_base 2>&1 | tee logs/pathB_'"$V"'_train_base.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train HRRR (23ch) ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_hrrr --use-hrrr 2>&1 | tee logs/pathB_'"$V"'_train_hrrr.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval baseline (quick seasonal) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_base.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_base_quick.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval HRRR (quick seasonal) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_hrrr.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_hrrr_quick.log'
  step=$((step+1))
done

SEQ+='
echo "==== MSE-VARIABLE BATCH DONE $(date) ===="
echo "Quick scorecards (compare base vs hrrr per variable):"
for V in '"${VARIABLES[*]}"'; do
  echo "  $V: logs/pathB_${V}_eval_base_quick.log  vs  logs/pathB_${V}_eval_hrrr_quick.log"
done'

tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(batch finished - press enter to close)'; read"

echo "Launched MSE-variable batch in tmux session '$SESSION'."
echo "  Variables:   ${VARIABLES[*]}"
echo "  Watch:       tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail a step: tail -f logs/pathB_station_pressure_train_hrrr.log"
echo "  Kill:        tmux kill-session -t $SESSION"
echo ""
echo "Quick seasonal evals (~4 weeks/model, ~30 min each):"
echo "  3 vars x [2 trains ~1h + 2 quick evals ~0.5h] ~= 9 hours total."
echo "  Run full-year evals later only for variables you want publication numbers on."
