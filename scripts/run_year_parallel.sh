#!/usr/bin/env bash
# run_year_parallel.sh
# ====================
# Run the 2025 year aggregate (stride-1, cached, KY crop) for all six variables
# CONCURRENTLY instead of sequentially. The variables are fully independent
# (separate Welford accumulators, separate output PDFs, no shared state), so
# running them in parallel collapses ~32 h sequential wall clock to ~5-6 h
# (the single-variable time), using the idle cores on the EPYC box.
#
# Each variable is its own process with its own station preload + geometry cache.
# That means the station dataset is loaded once PER variable process (6 loads
# total, a few seconds each) rather than shared, which is the small price of
# parallelism and is negligible against the hour loop.
#
# Usage:
#   bash scripts/run_year_parallel.sh
#   STRIDE=1 YEAR=2025 bash scripts/run_year_parallel.sh
#   VARS="air_temperature precip" bash scripts/run_year_parallel.sh   # subset
#
# Attach:  tmux attach -t year_parallel
# Each variable logs to logs/year_parallel_<ts>/<variable>.log

set -uo pipefail

SESSION="year_parallel"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

YEAR="${YEAR:-2025}"
STRIDE="${STRIDE:-1}"
VARS="${VARS:-air_temperature dew_point station_pressure solar_radiation wind_speed precip}"

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/year_parallel_$TS}"

if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching parallel year aggregate in tmux '$SESSION'"
  echo "  year=$YEAR  stride=$STRIDE"
  echo "  variables (parallel): $VARS"
  echo "  logs -> $LOGDIR   attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "YEAR='$YEAR' STRIDE='$STRIDE' VARS='$VARS' LOGDIR='$LOGDIR' bash '$0' --inside \
     2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"

stamp(){ date '+%Y-%m-%d %H:%M:%S'; }
echo "============================================================"
echo " PARALLEL YEAR AGGREGATE  started $(stamp)"
echo " year=$YEAR stride=$STRIDE"
echo " variables (each a separate process): $VARS"
echo " logs -> $LOGDIR"
echo "============================================================"

pids=()
names=()
for V in $VARS; do
  LOG="$LOGDIR/${V}.log"
  echo ">>> launching $V  ($(stamp))  -> $LOG"
  # each variable is its own python process running the year aggregate for that
  # single variable; they run concurrently and write independent output files.
  python scripts/generate_seasonal_figures.py --mode year --year "$YEAR" --stride "$STRIDE" \
    --crop --cached --variables "$V" > "$LOG" 2>&1 &
  pids+=($!)
  names+=("$V")
done

echo
echo ">>> all ${#pids[@]} variable processes launched; waiting for completion..."
echo "    (tail any with: tail -f $LOGDIR/<variable>.log)"

# wait for each, report status
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "  ok   ${names[$i]}  ($(stamp))"
  else
    rc=$?
    echo "  FAIL ${names[$i]} (rc=$rc)  ($(stamp))  see $LOGDIR/${names[$i]}.log"
    fail=$((fail+1))
  fi
done

echo "============================================================"
echo " PARALLEL YEAR AGGREGATE  finished $(stamp)   ($fail failures)"
echo " figures -> outputs/seasonal_figures/ (fig_aggmean/aggspread/aggrmse_<var>_ml-<method>_${YEAR}_s${STRIDE}.pdf)"
echo " logs    -> $LOGDIR"
echo "============================================================"
