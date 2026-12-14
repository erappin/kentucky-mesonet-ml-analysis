#!/usr/bin/env bash
# CRPS-quantile path: train precip (and optionally wind_gust_5min) with the
# quantile/pinball loss + softplus-floored monotone head, baseline + HRRR each,
# then quick seasonal eval reporting RMSE (median quantile) AND CRPS.
#
# Prereq (preflight-checked):
#   - src/training/quantile.py present
#   - train_unet_ddp.py imports it (CRPS-quantile branch)
#   - evaluate_leave_station_out.py imports it (median + CRPS scoring)
#
# Usage:
#   bash scripts/run_precip.sh            # precip only (default)
#   bash scripts/run_precip.sh --with-gust  # precip + wind_gust_5min
#   tmux attach -t precip                 # watch (Ctrl-b then d to detach)
#
# Logs: logs/pathB_<var>_{train,eval}_{base,hrrr}{,_quick}.log

set -euo pipefail

SESSION="precip"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"

VARS=(precip)
if [[ "${1:-}" == "--with-gust" ]]; then VARS=(precip wind_gust_5min); fi

TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"

mkdir -p "$ROOT/logs"
cd "$ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"
  exit 1
fi

# --- preflight: CRPS-quantile wiring present ---
Q="$ROOT/src/training/quantile.py"
[[ -f "$Q" ]] || { echo "ERROR: src/training/quantile.py missing. Install it first."; exit 3; }
grep -q "from src.training.quantile import" "$ROOT/scripts/train_unet_ddp.py" \
  || { echo "ERROR: train_unet_ddp.py does not import the quantile module."; exit 3; }
grep -q "from src.training.quantile import" "$ROOT/scripts/evaluate_leave_station_out.py" \
  || { echo "ERROR: evaluate_leave_station_out.py does not import the quantile module."; exit 3; }
# quick self-test of the quantile math (no torch needed for the numpy parts)
$PY - <<'PYEOF' || { echo "ERROR: quantile module self-test failed."; exit 3; }
import numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("q", "src/training/quantile.py")
q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
taus = np.array(q.DEFAULT_QUANTILES)
# perfect forecast -> CRPS ~ 0 ; biased +2 -> ~2
y = np.array([3.0]); perfect = np.tile(y[:,None],(1,len(taus)))
assert abs(q.crps_from_quantiles(perfect,y,taus)[0]) < 1e-6
assert abs(q.crps_from_quantiles(np.tile((y+2)[:,None],(1,len(taus))),y,taus)[0]-2.0) < 1e-6
print("  quantile self-test OK (CRPS perfect~0, biased+2~2.0)")
PYEOF
echo "Preflight OK: CRPS-quantile path wired and self-tested."

read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "==== PRECIP/GUST CRPS PATH START \$(date) ===="
EOF

step=1; total=$(( ${#VARS[@]} * 4 ))
for V in "${VARS[@]}"; do
  TRAIN="--variable $V --workers 8 --epochs 80 --per-gpu-batch 8 --samples-per-epoch 4000 \
    --train-start $TRAIN_START --train-end $TRAIN_END --val-start $VAL_START --val-end $VAL_END"
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train baseline (CRPS-quantile) ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_base 2>&1 | tee logs/pathB_'"$V"'_train_base.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' train HRRR ----"
'"$TORCHRUN"' scripts/train_unet_ddp.py '"$TRAIN"' --tag pathB_hrrr --use-hrrr 2>&1 | tee logs/pathB_'"$V"'_train_hrrr.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval baseline (quick; RMSE+CRPS) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_base.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_base_quick.log'
  step=$((step+1))
  SEQ+='
echo "---- ['"$step"'/'"$total"'] '"$V"' eval HRRR (quick; RMSE+CRPS) ----"
'"$PY"' scripts/evaluate_leave_station_out.py --variable '"$V"' --quick \
  --checkpoint checkpoints/unet_'"$V"'_pathB_hrrr.pt --start '"$EVAL_START"' --end '"$EVAL_END"' \
  2>&1 | tee logs/pathB_'"$V"'_eval_hrrr_quick.log'
  step=$((step+1))
done

SEQ+='
echo "==== PRECIP/GUST CRPS PATH DONE $(date) ===="
echo "Scorecards (RMSE on the median quantile + CRPS in physical units):"
for V in '"${VARS[*]}"'; do
  echo "  $V: logs/pathB_${V}_eval_base_quick.log  vs  logs/pathB_${V}_eval_hrrr_quick.log"
done'

tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(precip path finished - press enter to close)'; read"

echo "Launched precip/gust CRPS path in tmux session '$SESSION'."
echo "  Variables:   ${VARS[*]}"
echo "  Watch:       tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail:        tail -f logs/pathB_precip_train_base.log"
echo "  Kill:        tmux kill-session -t $SESSION"
echo ""
echo "What to read: precip is zero-inflated, so RMSE is dominated by the rare"
echo "wet hours; CRPS is the more informative metric (it scores the full"
echo "predictive distribution). The median quantile is the deterministic point"
echo "prediction that will enter the stacker."
