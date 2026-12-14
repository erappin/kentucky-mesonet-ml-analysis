#!/usr/bin/env bash
# run_crossyear_aggregates.sh
# ===========================
# One tmux launch -> the YEAR AGGREGATES for 2024 and 2025 (all seven methods,
# per-method time-mean / spread / RMSE figures + per-year summary tables), THEN
# a merged CROSS-YEAR comparison table (2024 vs 2025 side by side per variable
# and method, with year-to-year deltas) that supports a "the bias structure is
# stable across years" statement in the manuscript.
#
# Difference from run_manuscript_figures.sh: that script does days + years but
# writes only per-year tables. This one is year-only and ADDS the cross-year
# merge (crossyear_table.py) as a final step.
#
# Year aggregates hold ~4 GB of cached geometry per variable process, so this
# runs ONE VARIABLE AT A TIME by default (MAXPROC=1, OOM-safe). Raise MAXPROC
# after checking `free -g` (each process ~4 GB; safe concurrency ~ (avail-4)/4).
#
# Usage:
#   bash scripts/run_crossyear_aggregates.sh
#   MAXPROC=2 bash scripts/run_crossyear_aggregates.sh
#   STRIDE=1 YEARS='2024 2025' bash scripts/run_crossyear_aggregates.sh
#
# Attach:  tmux attach -t crossyear
# Logs:    logs/crossyear_<ts>/

set -uo pipefail

SESSION="crossyear"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

MARGIN="${MARGIN:-0.2}"
STRIDE="${STRIDE:-1}"
GRID_STRIDE="${GRID_STRIDE:-3}"    # spatial cell subsample for year aggregate (domain-mean invariant, ~9x faster)
MAXPROC="${MAXPROC:-1}"
YEARS="${YEARS:-2024 2025}"
VARS="${VARS:-air_temperature dew_point station_pressure solar_radiation wind_u wind_v precip}"

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/crossyear_$TS}"

# ---------- relaunch inside tmux ----------
if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching cross-year aggregates in tmux '$SESSION'"
  echo "  years='$YEARS'  stride=$STRIDE  maxproc=$MAXPROC"
  echo "  logs -> $LOGDIR   attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "MARGIN='$MARGIN' STRIDE='$STRIDE' GRID_STRIDE='$GRID_STRIDE' MAXPROC='$MAXPROC' YEARS='$YEARS' \
     VARS='$VARS' LOGDIR='$LOGDIR' bash '$0' --inside 2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

# ---------- inside tmux ----------
mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"
stamp(){ date '+%Y-%m-%d %H:%M:%S'; }
hr(){ printf '%s\n' "============================================================"; }

hr
echo " CROSS-YEAR AGGREGATES  started $(stamp)"
echo " years='$YEARS'  stride=$STRIDE  maxproc=$MAXPROC"
echo " logs -> $LOGDIR"
hr

# ============================================================ per-year aggregate
for Y in $YEARS; do
  echo
  echo ">>> YEAR AGGREGATE $Y (stride $STRIDE, $MAXPROC var(s) at a time)  ($(stamp))"

  vars_arr=($VARS); nvar=${#vars_arr[@]}
  declare -a slot_pid slot_name
  for ((s=0; s<MAXPROC; s++)); do slot_pid[$s]=0; slot_name[$s]=""; done
  vi=0; fail=0

  launch(){  # slot, var
    local slot="$1" V="$2"
    local log="$LOGDIR/year_${Y}_${V}.log"
    echo "  [$(stamp)] $Y slot $slot -> $V  ($log)"
    python scripts/manuscript_figures.py --mode year --year "$Y" --stride "$STRIDE" \
      --cached --variables "$V" --margin "$MARGIN" --grid-stride "$GRID_STRIDE" > "$log" 2>&1 &
    slot_pid[$slot]=$!; slot_name[$slot]="$V"
  }

  for ((s=0; s<MAXPROC && vi<nvar; s++)); do launch "$s" "${vars_arr[$vi]}"; vi=$((vi+1)); done
  while :; do
    running=0
    for ((s=0; s<MAXPROC; s++)); do
      pid=${slot_pid[$s]}
      if [[ $pid -ne 0 ]]; then
        if kill -0 "$pid" 2>/dev/null; then running=$((running+1))
        else
          wait "$pid"; rc=$?
          if [[ $rc -eq 0 ]]; then echo "  [$(stamp)] ok   $Y ${slot_name[$s]}"
          else echo "  [$(stamp)] FAIL $Y ${slot_name[$s]} (rc=$rc)  see $LOGDIR/year_${Y}_${slot_name[$s]}.log"; fail=$((fail+1)); fi
          slot_pid[$s]=0; slot_name[$s]=""
          if [[ $vi -lt $nvar ]]; then launch "$s" "${vars_arr[$vi]}"; vi=$((vi+1)); running=$((running+1)); fi
        fi
      fi
    done
    [[ $running -eq 0 && $vi -ge $nvar ]] && break
    sleep 15
  done
  echo ">>> year $Y done ($fail failures)  ($(stamp))"
done

# ============================================================ cross-year merge
echo
echo ">>> CROSS-YEAR COMPARISON TABLE  ($(stamp))"
# crossyear_table.py takes exactly two years, earlier first
set -- $YEARS
if [[ $# -ge 2 ]]; then
  Y0="$1"; Y1="$2"
  LOG="$LOGDIR/crossyear_merge.log"
  set +e
  python scripts/crossyear_table.py --stride "$STRIDE" --years "$Y0" "$Y1" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  [[ $rc -ne 0 ]] && echo "  !! cross-year merge FAILED (rc=$rc); see $LOG" || echo "  ok cross-year merge"
else
  echo "  (need two years for the cross-year table; got: $YEARS)"
fi

hr
echo " CROSS-YEAR AGGREGATES  finished $(stamp)"
echo " outputs -> outputs/manuscript_figures/"
echo "   per year: aggmean_*, aggspread_*, aggrmse_*, aggregate_summary_<year>_s${STRIDE}.csv"
echo "   cross-year: crossyear_comparison_s${STRIDE}.csv  (+ .txt readable)"
echo " logs    -> $LOGDIR"
hr
