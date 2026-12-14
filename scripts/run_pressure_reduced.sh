#!/usr/bin/env bash
# run_pressure_reduced.sh
# Pressure baseline with altitude-reduction, flag hardcoded so it can't be
# dropped by nested tmux quoting. Self-wraps in tmux, env-safe.
set -euo pipefail
SESSION="press"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
LOG="$ROOT/logs/pressure_reduced_$(date +%Y%m%d_%H%M%S).log"

if [[ -z "${TMUX:-}" ]]; then
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "session exists; tmux attach -t $SESSION"; exit 1; }
  mkdir -p "$ROOT/logs"
  tmux new-session -d -s "$SESSION" "bash '$0' --inside 2>&1 | tee '$LOG'"
  echo "launched. attach: tmux attach -t $SESSION   log: $LOG"
  exit 0
fi

source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"
echo ">>> running pressure baseline WITH --reduce-pressure"
python scripts/hrrr_baselines.py --variables pressure --reduce-pressure
echo ">>> DONE -- read the 'ALTITUDE-REDUCTION OI **ACTIVE**' line and the OI RMSE (expect < 3.00)"
