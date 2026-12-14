#!/usr/bin/env bash
# ============================================================================
# HRRR-vs-STATION BIAS SWEEP  (model-free interannual-drift evidence)
# ============================================================================
# Runs hrrr_station_bias.py for every (variable, year) in one detached tmux
# session. CPU-only, sequential (the extractor is light); resumable on output
# JSON existence. Years 2021-2025; the five variables with a direct HRRR analog.
#
# GUARD: the channel index + denorm path must be confirmed on ONE run first
# (the self-check in hrrr_station_bias.py). This launcher refuses to mass-run
# until at least one hrrrbias_*.json exists (proof a single run succeeded and
# the channel self-check passed), unless you pass --force. So the intended
# workflow is:
#     python scripts/hrrr_station_bias.py --variable air_temperature --year 2021
#     # confirm self-check says OK, bias is plausible, JSON written
#     bash scripts/run_hrrr_bias_sweep.sh
#
# Usage:
#   bash scripts/run_hrrr_bias_sweep.sh            # launch detached sweep
#   bash scripts/run_hrrr_bias_sweep.sh --force    # skip the one-run guard
#   bash scripts/run_hrrr_bias_sweep.sh --status
#   tmux attach -t hrrrbias
#
# Outputs: outputs/reports/hrrrbias_<var>_<year>.json
# Logs:    logs/hrrrbias_<var>_<year>.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HOME/mesonet_interpolation"
PY="python"
SESSION="hrrrbias"
REPORT_DIR="$ROOT/outputs/reports"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$REPORT_DIR"

YEARS=(2021 2022 2023 2024 2025)
VARS=(air_temperature dew_point station_pressure wind_u wind_v)
# Stride is hardwired to 1 (every hour, exact). The tile-shrink optimization in
# hrrr_station_bias.py already makes each run fast, so there is no reason to
# subsample hours -- stride 1 gives the exact, uniformly-sampled bias that goes
# in the manuscript, and avoids any diurnal-aliasing concern from a fixed
# every-Nth-hour grid.

json_path() { echo "$REPORT_DIR/hrrrbias_${1}_${2}.json"; }   # var, year

if [[ "${1:-}" == "--status" ]]; then
  echo "HRRR-vs-station bias sweep status:"
  printf "  %-20s %s\n" "variable" "${YEARS[*]}"
  for V in "${VARS[@]}"; do
    line="  $(printf '%-20s' "$V")"
    for Y in "${YEARS[@]}"; do
      if [[ -f "$(json_path "$V" "$Y")" ]]; then line+=" done"; else line+=" ----"; fi
    done
    echo "$line"
  done
  exit 0
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"; exit 1
fi

# GUARD: require one validated run first, unless --force.
FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1
if [[ $FORCE -eq 0 ]]; then
  shopt -s nullglob
  existing=("$REPORT_DIR"/hrrrbias_*.json)
  if [[ ${#existing[@]} -eq 0 ]]; then
    echo "REFUSING to mass-launch: no hrrrbias_*.json exists yet."
    echo "Run ONE extraction manually first so the channel self-check is confirmed:"
    echo "  python scripts/hrrr_station_bias.py --variable air_temperature --year 2021"
    echo "Confirm it prints 'self-check ... -> OK' and writes a JSON, then rerun this,"
    echo "or pass --force to skip this guard."
    exit 2
  fi
  echo "Guard OK: found ${#existing[@]} existing hrrrbias JSON(s) -> channel validated."
fi

# build the sequential plan (skip existing outputs)
PLAN='set -e
cd "'"$ROOT"'"
echo "######## HRRR-vs-STATION BIAS SWEEP START $(date) ########"'
n_todo=0
for V in "${VARS[@]}"; do
  for Y in "${YEARS[@]}"; do
    jp="$(json_path "$V" "$Y")"
    lg="$LOG_DIR/hrrrbias_${V}_${Y}.log"
    if [[ -f "$jp" ]]; then
      PLAN+='
echo "[skip] '"$V"' '"$Y"' (json exists)"'
    else
      n_todo=$((n_todo+1))
      PLAN+='
echo "==== '"$V"' '"$Y"'  $(date) ===="
'"$PY"' scripts/hrrr_station_bias.py --variable '"$V"' --year '"$Y"' --stride 1 2>&1 | tee "'"$lg"'"
if [[ ! -f "'"$jp"'" ]]; then echo "[FAIL] '"$V"' '"$Y"' wrote no JSON -- stopping (likely channel/units issue)"; exit 1; fi'
    fi
  done
done
PLAN+='
echo "######## HRRR-vs-STATION BIAS SWEEP DONE $(date) ########"
'"$PY"' scripts/hrrr_bias_trajectory.py || true'

if [[ $n_todo -eq 0 ]]; then
  echo "Nothing to do -- all 25 outputs already present."
  bash "$HERE/run_hrrr_bias_sweep.sh" --status
  exit 0
fi

RUNFILE="$LOG_DIR/.hrrrbias_plan.sh"
printf '%s\n' "$PLAN" > "$RUNFILE"; chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(sweep finished - press enter to close)'; read"

echo "Launched HRRR-bias sweep in tmux '$SESSION'."
echo "  Runs to do this launch: $n_todo (of 25); resumable on JSON existence."
echo "  Hour stride: 1 (every hour, exact)."
echo "  Watch:  tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Status: bash scripts/run_hrrr_bias_sweep.sh --status"
echo "  Tail:   tail -f logs/hrrrbias_air_temperature_2021.log"
echo "  Kill:   tmux kill-session -t $SESSION"
echo ""
echo "NOTE: the plan STOPS on the first run that writes no JSON (channel/units"
echo "issue), so a layout problem surfaces immediately rather than 25 bad files."
echo "When done it auto-runs hrrr_bias_trajectory.py for the drift summary."
