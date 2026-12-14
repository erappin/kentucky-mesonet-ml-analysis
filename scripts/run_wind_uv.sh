#!/usr/bin/env bash
# Wind (option 4): train wind_u and wind_v as independent linear MSE targets
# (baseline + HRRR each) on 2023, quick seasonal eval all four. u/v components
# are interpolate-safe (unlike circular wd10); HRRR u10/v10 give the residual.
# speed = sqrt(u^2+v^2) is reconstructed downstream.
#
# Prereq: updated src/data/tile_dataset.py (wind_u/wind_v derived vars + u10/v10
# residual mapping). A preflight checks the wiring AND that physical_output_head
# does not clamp signed wind components.
#
# Usage:
#   bash scripts/run_wind_uv.sh        # launch detached
#   tmux attach -t winduv              # watch (Ctrl-b then d to detach)
#
# Logs: logs/pathB_wind_{u,v}_{train,eval}_{base,hrrr}.log

set -euo pipefail

SESSION="winduv"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"
COMPONENTS=(wind_u wind_v)

TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"

mkdir -p "$ROOT/logs"
cd "$ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"
  exit 1
fi

# --- preflight 1: wind wiring present ---
TDS="$ROOT/src/data/tile_dataset.py"
if ! grep -q '"wind_u": "wind_u"' "$TDS" || ! grep -q '"wind_u": "u10"' "$TDS"; then
  echo "ERROR: wind_u/wind_v wiring (derived vars + u10/v10 residual) not found in tile_dataset.py."
  echo "       Install the updated tile_dataset.py before running."; exit 3
fi
echo "Preflight 1 OK: wind_u/wind_v derived vars + u10/v10 residual mapping present."

# --- preflight 2: physical_output_head must NOT clamp signed components ---
echo "Preflight 2: checking physical_output_head preserves negative wind components..."
if [[ -f "$ROOT/scripts/probe_wind_output_head.py" ]]; then
  $PY scripts/probe_wind_output_head.py | tee /tmp/wind_head_probe.txt
  if grep -q "PROBLEM for signed wind" /tmp/wind_head_probe.txt; then
    echo "ABORT: physical_output_head clamps wind_u/wind_v to >=0, which corrupts"
    echo "       signed components. Add an identity branch for wind_u/wind_v in"
    echo "       src/models/attention_unet.py:physical_output_head, then rerun."
    exit 4
  fi
  echo "Preflight 2 OK: signed wind components preserved."
else
  echo "WARN: probe_wind_output_head.py not found; skipping the clamp check."
  echo "      Verify manually that physical_output_head does not relu/clamp wind_u/wind_v."
fi

read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "==== WIND U/V START \$(date) ===="
EOF

step=1; total=$(( ${#COMPONENTS[@]} * 4 ))
for V in "${COMPONENTS[@]}"; do
  TRAIN="--variable $V --workers 8 --epochs 80 --per-gpu-batch 8 --samples-per-epoch 4000 \
    --train-start $TRAIN_START --train-end $TRAIN_END --val-start $VAL_START --val-end $VAL_END"
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train baseline ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_base 2>&1 | tee logs/pathB_'"$V"'_train_base.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train HRRR ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_hrrr --use-hrrr 2>&1 | tee logs/pathB_'"$V"'_train_hrrr.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval baseline (quick) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_base.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_base_quick.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval HRRR (quick) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_hrrr.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_hrrr_quick.log'
  step=$((step+1))
done

SEQ+='
echo "==== WIND U/V DONE $(date) ===="
echo "Per-component scorecards (RMSE in m/s):"
for V in '"${COMPONENTS[*]}"'; do
  echo "  $V: logs/pathB_${V}_eval_base_quick.log  vs  logs/pathB_${V}_eval_hrrr_quick.log"
done
echo "NOTE: u/v RMSE is per-component. Vector wind-speed RMSE is reconstructed"
echo "      downstream as sqrt(u^2+v^2); per-component HRRR effect is the signal here."'

tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(wind u/v finished - press enter to close)'; read"

echo "Launched wind u/v in tmux session '$SESSION'."
echo "  Watch:       tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail a step: tail -f logs/pathB_wind_u_train_hrrr.log"
echo "  Kill:        tmux kill-session -t $SESSION"
echo ""
echo "Timing: 2 components x [2 trains ~1h + 2 quick evals ~0.5h] ~= 6 hours."
echo "Runs on GPU; the 2021-2022 HRRR fetch runs independently on CPU/network."
