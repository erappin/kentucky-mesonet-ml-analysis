#!/usr/bin/env bash
# run_recheck_windprecip.sh -- aggregate re-check for the variables whose
# observation truth changed in the precip provenance fix.
#
# Producer identified from logs/crossyear_20260717_121756/master.log:
#   python scripts/manuscript_figures.py --mode year --year <Y> \
#          --stride 1 --variables <VAR>
# writing outputs/manuscript_figures/aggregate_summary_<Y>_s1_<VAR>.csv
#
# This launcher:
#   0. protects the ORIGINAL CSVs (the producer overwrites in place)
#   1. reruns the six variable-years (wind_u, wind_v, precip x 2024, 2025)
#      sequentially under MAXPROC=1  [~16 h total at ~2.5-3 h each]
#   2. regenerates the cross-year merge (crossyear_table.py) into a
#      recheck copy
#   3. diffs backup vs new at 4-decimal reported precision -> verdict
#
# Usage:  bash scripts/run_recheck_windprecip.sh

set -u
REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="agg_recheck"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/agg_recheck_${STAMP}"
MF="$REPO/outputs/manuscript_figures"
BAK="$REPO/outputs/manuscript_figures_v1_precheck"
VARS="wind_u wind_v precip"
YEARS="2024 2025"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "FATAL: tmux session $SESSION already exists"; exit 1
fi
if [ -z "${TMUX:-}" ] && [ -z "${AGG_WRAPPED:-}" ]; then
  exec tmux new-session -s "$SESSION" \
    "AGG_WRAPPED=1 bash '$0' $*; echo; echo '=== recheck done; enter to close ==='; read"
fi

set +u; source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate mesonet-interp; set -u
[ "$CONDA_DEFAULT_ENV" = "mesonet-interp" ] || { echo FATAL env; exit 1; }
cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
export MAXPROC=1
log(){ echo "$@" | tee -a "$LOGDIR/campaign.log"; }
log "AGG RECHECK $STAMP  vars: $VARS  years: $YEARS  (MAXPROC=1)"

# ---------- 0. protect originals ------------------------------------
if [ -d "$BAK" ]; then
  log ">>> [0] backup already exists at $BAK (keeping it as the reference)"
else
  mkdir -p "$BAK"
  for Y in $YEARS; do for V in $VARS; do
    cp "$MF/aggregate_summary_${Y}_s1_${V}.csv" "$BAK/" \
      || { log "FATAL: original aggregate_summary_${Y}_s1_${V}.csv missing"; exit 1; }
  done; done
  cp "$MF/crossyear_comparison_s1.csv" "$BAK/" 2>/dev/null || true
  log ">>> [0] originals protected -> $BAK"
fi

# ---------- gate: producer must read validity from the cache ---------
grep -qn "is_valid" scripts/manuscript_figures.py \
  || { log "FATAL: manuscript_figures.py does not reference is_valid; the"
       log "  truth-mask assumption fails -- stop and inspect."; exit 1; }

# ---------- 1. rerun the six variable-years --------------------------
for Y in $YEARS; do for V in $VARS; do
  log ">>> [1] $Y $V  ($(date +%H:%M))"
  python scripts/manuscript_figures.py --mode year --year "$Y" \
    --stride 1 --variables "$V" \
    2>&1 | tee "$LOGDIR/year_${Y}_${V}.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: $Y $V failed"; exit 1; }
done; done

# ---------- 2. cross-year merge (recheck copy) -----------------------
log ">>> [2] cross-year merge"
python scripts/crossyear_table.py 2>&1 | tee "$LOGDIR/crossyear.log" || \
  log "  (crossyear_table.py failed or needs args -- see log; per-year "\
"CSVs are still the authoritative diff inputs)"

# ---------- 3. verdict ----------------------------------------------
log ">>> [3] diff backup vs new at reported precision"
python scripts/compare_aggregate_recheck.py \
  --old-dir "$BAK" --new-dir "$MF" \
  --vars $VARS --years $YEARS 2>&1 | tee "$LOGDIR/verdict.txt"
RC=${PIPESTATUS[0]}
log "verdict rc=$RC  (0 = tables stand; 3 = listed cells change)"
log "paste $LOGDIR/verdict.txt back for the ledger / v13 decision."
