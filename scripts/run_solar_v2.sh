#!/usr/bin/env bash
# Solar v2: retrain solar_radiation (base + HRRR) after the cos_sza channel and
# clear-sky-ratio normalization fixes, then quick seasonal eval of both. Runs in
# a detached tmux session so it survives SSH drops.
#
# Prereq: the updated src/data/tile_dataset.py (real cos_sza + 'csk' csk family)
# and scripts/evaluate_leave_station_out.py (csk denorm) must be in place. A
# preflight checks for both before launching.
#
# Usage:
#   bash scripts/run_solar_v2.sh        # launch detached
#   tmux attach -t solarv2              # watch (Ctrl-b then d to detach)
#
# Logs: logs/pathB_solar_radiation_{train,eval}_{base,hrrr}_v2.log

set -euo pipefail

SESSION="solarv2"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"
V="solar_radiation"

TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"

COMMON_TRAIN="--variable $V --workers 8 --epochs 80 \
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

# --- preflight: confirm BOTH solar fixes are present before retraining ---
TDS="$ROOT/src/data/tile_dataset.py"
EVAL="$ROOT/scripts/evaluate_leave_station_out.py"
if ! grep -q 'def solar_cos_zenith' "$TDS"; then
  echo "ERROR: solar_cos_zenith (cos_sza channel) not found in tile_dataset.py."
  echo "       Install the updated tile_dataset.py before running."; exit 3
fi
if ! grep -q '"csk"' "$TDS" && ! grep -q "'csk'" "$TDS"; then
  echo "ERROR: clear-sky-ratio ('csk') normalization not found in tile_dataset.py."
  echo "       Install the updated tile_dataset.py before running."; exit 3
fi
if ! grep -q '_denormalize' "$EVAL"; then
  echo "ERROR: evaluate_leave_station_out.py lacks the csk-aware _denormalize delegation."
  echo "       Install the updated evaluator before running."; exit 3
fi
echo "Preflight OK: cos_sza + clear-sky-ratio + csk-aware evaluator all present."

read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "==== SOLAR v2 START \$(date) ===="

echo "---- [1/4] train baseline (13ch, real cos_sza + clear-sky target) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_base \
    2>&1 | tee logs/pathB_solar_radiation_train_base_v2.log

echo "---- [2/4] train HRRR (23ch) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_hrrr --use-hrrr \
    2>&1 | tee logs/pathB_solar_radiation_train_hrrr_v2.log

echo "---- [3/4] quick seasonal eval baseline ----"
$PY scripts/evaluate_leave_station_out.py --variable $V --quick \
    --checkpoint checkpoints/unet_${V}_pathB_base.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_solar_radiation_eval_base_quick_v2.log

echo "---- [4/4] quick seasonal eval HRRR ----"
$PY scripts/evaluate_leave_station_out.py --variable $V --quick \
    --checkpoint checkpoints/unet_${V}_pathB_hrrr.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_solar_radiation_eval_hrrr_quick_v2.log

echo "==== SOLAR v2 DONE \$(date) ===="
echo "Check the 00-06 / 06-12 bias (was +170 W/m2; should now be near 0):"
echo "  baseline: logs/pathB_solar_radiation_eval_base_quick_v2.log"
echo "  hrrr:     logs/pathB_solar_radiation_eval_hrrr_quick_v2.log"
EOF

tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(solar v2 finished - press enter to close)'; read"

echo "Launched solar v2 in tmux session '$SESSION'."
echo "  Watch:       tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail a step: tail -f logs/pathB_solar_radiation_train_hrrr_v2.log"
echo "  Kill:        tmux kill-session -t $SESSION"
echo ""
echo "Timing: 2 trains (~1h each) + 2 quick evals (~0.5h each) ~= 3 hours."
echo "Success test: the 00-06 and 06-12 time-of-day bias collapses toward 0."
