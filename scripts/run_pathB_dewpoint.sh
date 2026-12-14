#!/usr/bin/env bash
# Dewpoint confirmation case: train baseline (13ch) + HRRR (23ch) on 2023,
# evaluate both on full 2024. Runs the whole sequence in a detached tmux session
# so it survives SSH drops. Mirrors run_pathB.sh but for --variable dew_point.
#
# Usage:
#   bash scripts/run_pathB_dewpoint.sh     # launch detached
#   tmux attach -t dewpoint                # watch  (Ctrl-b then d to detach)
#
# Logs: logs/pathB_dew_point_*.log

set -euo pipefail

SESSION="dewpoint"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"

TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"

COMMON_TRAIN="--variable dew_point --workers 8 --epochs 80 \
  --per-gpu-batch 8 --samples-per-epoch 4000 \
  --train-start $TRAIN_START --train-end $TRAIN_END \
  --val-start $VAL_START --val-end $VAL_END"

mkdir -p "$ROOT/logs"
cd "$ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"
  echo "Or kill it first: tmux kill-session -t $SESSION"
  exit 1
fi

read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "==== DEWPOINT START \$(date) ===="

echo "---- [1/4] train baseline (13ch) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_base \
    2>&1 | tee logs/pathB_dew_point_train_base.log

echo "---- [2/4] train HRRR (23ch) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_hrrr --use-hrrr \
    2>&1 | tee logs/pathB_dew_point_train_hrrr.log

echo "---- [3/4] evaluate baseline on full 2024 ----"
$PY scripts/evaluate_leave_station_out.py --variable dew_point \
    --checkpoint checkpoints/unet_dew_point_pathB_base.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_dew_point_eval_base.log

echo "---- [4/4] evaluate HRRR on full 2024 ----"
$PY scripts/evaluate_leave_station_out.py --variable dew_point \
    --checkpoint checkpoints/unet_dew_point_pathB_hrrr.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_dew_point_eval_hrrr.log

echo "==== DEWPOINT DONE \$(date) ===="
echo "Compare scorecards (focus on >=450m highland + DJF/SON):"
echo "  baseline: logs/pathB_dew_point_eval_base.log"
echo "  hrrr:     logs/pathB_dew_point_eval_hrrr.log"
EOF

tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(dewpoint finished - press enter to close)'; read"

echo "Launched dewpoint run in tmux session '$SESSION'."
echo "  Watch:       tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail a step: tail -f logs/pathB_dew_point_train_hrrr.log"
echo "  Kill:        tmux kill-session -t $SESSION"
