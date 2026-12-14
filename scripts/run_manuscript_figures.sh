#!/usr/bin/env bash
# run_manuscript_figures.sh
# =========================
# One tmux launch -> all Part A comparison outputs from manuscript_figures.py,
# using the seven agreed methods (bilinear, nearest [HRRR]; idw, linear,
# linear_rbf, tps_rbf, kriging [obs]):
#
#   STAGE 1  DAILY SNAPSHOTS for the four case-study dates (fast): field figures,
#            ML-minus-method difference figures, one combined CSV per date, and
#            the snapshot summary table.
#   STAGE 2  YEAR AGGREGATE for 2025 (stride-1) and 2024 (stride-1): per-method
#            time-mean / spread / RMSE figures + the aggregate summary table.
#
# The year aggregate holds ~4 GB of cached geometry PER variable process, so
# running all variables at once OOM-killed a prior run. This orchestrator runs
# the year aggregate ONE VARIABLE AT A TIME by default (MAXPROC=1, safest), or a
# small capped number if you set MAXPROC higher after checking `free -g`. The
# day snapshots are cheap (single hours) and run in one process.
#
# Usage:
#   bash scripts/run_manuscript_figures.sh
#   MAXPROC=2 bash scripts/run_manuscript_figures.sh           # 2 year-vars at once
#   DO_DAYS=0 bash scripts/run_manuscript_figures.sh           # skip snapshots
#   YEARS='2025' bash scripts/run_manuscript_figures.sh        # 2025 aggregate only
#   DATES='2025-05-08T21' bash scripts/run_manuscript_figures.sh
#
# Attach:  tmux attach -t manuscript_figs
# Logs:    logs/manuscript_figs_<ts>/

set -uo pipefail

SESSION="manuscript_figs"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

MARGIN="${MARGIN:-0.2}"
STRIDE="${STRIDE:-1}"
MAXPROC="${MAXPROC:-1}"          # concurrent year-aggregate variable processes
DO_DAYS="${DO_DAYS:-1}"
DO_YEAR="${DO_YEAR:-1}"
YEARS="${YEARS:-2025 2024}"
DATES="${DATES:-2025-02-07T00 2025-05-08T21 2025-08-20T21 2025-09-25T03}"
VARS="${VARS:-air_temperature dew_point station_pressure solar_radiation wind_u wind_v precip}"

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/manuscript_figs_$TS}"

# ---------- relaunch inside tmux ----------
if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching manuscript figures in tmux '$SESSION'"
  echo "  days=$DO_DAYS  year=$DO_YEAR  years='$YEARS'  stride=$STRIDE  maxproc=$MAXPROC"
  echo "  dates: $DATES"
  echo "  logs -> $LOGDIR   attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "MARGIN='$MARGIN' STRIDE='$STRIDE' MAXPROC='$MAXPROC' DO_DAYS='$DO_DAYS' \
     DO_YEAR='$DO_YEAR' YEARS='$YEARS' DATES='$DATES' VARS='$VARS' LOGDIR='$LOGDIR' \
     bash '$0' --inside 2>&1 | tee '$LOGDIR/master.log'"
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
echo " MANUSCRIPT FIGURES  started $(stamp)"
echo " days=$DO_DAYS  year=$DO_YEAR  years='$YEARS'  stride=$STRIDE  maxproc=$MAXPROC"
echo " logs -> $LOGDIR"
hr

# ============================================================ STAGE 1: daily snapshots
if [[ "$DO_DAYS" == "1" ]]; then
  echo
  echo ">>> STAGE 1: daily snapshots ($DATES)  ($(stamp))"
  LOG="$LOGDIR/days.log"
  set +e
  python scripts/manuscript_figures.py --mode days --dates $DATES \
    --variables $VARS --margin "$MARGIN" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  [[ $rc -ne 0 ]] && echo "  !! snapshots FAILED (rc=$rc); continuing.  see $LOG" || echo "  ok snapshots"
else
  echo ">>> STAGE 1 skipped (DO_DAYS=0)"
fi

# ============================================================ STAGE 2: year aggregate(s)
if [[ "$DO_YEAR" == "1" ]]; then
  for Y in $YEARS; do
    echo
    echo ">>> STAGE 2: year aggregate $Y (stride $STRIDE, $MAXPROC var(s) at a time)  ($(stamp))"

    # slot scheduler: at most MAXPROC variable processes at once (memory cap).
    vars_arr=($VARS); nvar=${#vars_arr[@]}
    declare -a slot_pid slot_name
    for ((s=0; s<MAXPROC; s++)); do slot_pid[$s]=0; slot_name[$s]=""; done
    vi=0; fail=0

    launch(){  # slot, var
      local slot="$1" V="$2"
      local log="$LOGDIR/year_${Y}_${V}.log"
      echo "  [$(stamp)] $Y slot $slot -> $V  ($log)"
      python scripts/manuscript_figures.py --mode year --year "$Y" --stride "$STRIDE" \
        --cached --variables "$V" --margin "$MARGIN" > "$log" 2>&1 &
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
else
  echo ">>> STAGE 2 skipped (DO_YEAR=0)"
fi

hr
echo " MANUSCRIPT FIGURES  finished $(stamp)"
echo " outputs -> outputs/manuscript_figures/"
echo "   daily:  field_*, diff_*, combined_<date>.csv, snapshot_summary.csv"
echo "   yearly: aggmean_*, aggspread_*, aggrmse_*, aggregate_summary_<year>_s<stride>.csv"
echo " logs    -> $LOGDIR"
hr
