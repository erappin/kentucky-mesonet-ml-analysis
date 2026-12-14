#!/usr/bin/env bash
# recheck_aggregates.sh -- recompute the cross-year verification
# aggregates for the variables whose observation truth changed in the
# precip provenance fix (wind_u, wind_v, precip; gust is not in the
# manuscript aggregate tables), then diff against the originals at
# reported precision.
#
# The interpolation predictions are unchanged (models untouched); only
# the is_valid mask of the truth moved (wind -14,120 h, precip -8,276 h),
# so ONLY the aggregate/eval step reruns, against the corrected cache.
#
# MAXPROC stays 1 (>=4 degrades 10x and OOM-kills large variables).
# Originals are NEVER overwritten: new outputs go to outputs/recheck_agg/.
#
# Usage:
#   bash scripts/recheck_aggregates.sh
#   AGG_CMD_TEMPLATE="python scripts/<script>.py --variable {VAR} --year {YEAR} --out {OUT}" \
#     bash scripts/recheck_aggregates.sh          # if autodetect fails
#   ORIG_DIR=/path/to/original/aggregate_csvs \
#     bash scripts/recheck_aggregates.sh          # if originals not found

set -u
REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="agg_recheck"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/agg_recheck_${STAMP}"
NEWDIR="$REPO/outputs/recheck_agg"
VARS="wind_u wind_v precip"
YEARS="2024 2025"

if [ -z "${TMUX:-}" ] && [ -z "${AGG_WRAPPED:-}" ]; then
  exec tmux new-session -s "$SESSION" \
    "AGG_WRAPPED=1 AGG_CMD_TEMPLATE='${AGG_CMD_TEMPLATE:-}' ORIG_DIR='${ORIG_DIR:-}' bash '$0' $*; \
     echo; echo '=== recheck finished; press enter ==='; read"
fi

set +u; source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate mesonet-interp; set -u
[ "$CONDA_DEFAULT_ENV" = "mesonet-interp" ] || { echo FATAL env; exit 1; }
cd "$REPO" || exit 1
mkdir -p "$LOGDIR" "$NEWDIR"
export MAXPROC=1
log(){ echo "$@" | tee -a "$LOGDIR/campaign.log"; }

log "AGG RECHECK $STAMP -> $LOGDIR  (MAXPROC=$MAXPROC)"

# ---------------- 0. locate the aggregate entry point ----------------
if [ -z "${AGG_CMD_TEMPLATE:-}" ]; then
  log ">>> [0] autodetecting the aggregate script"
  grep -rln "aggregate_summary" scripts/*.py | tee "$LOGDIR/candidates.txt"
  CAND="$(grep -rln "aggregate_summary" scripts/*.py | head -1 || true)"
  if [ -z "$CAND" ]; then
    log "FATAL: no scripts/*.py writes aggregate_summary. Set AGG_CMD_TEMPLATE."
    exit 1
  fi
  log "  candidate: $CAND -- its --help follows (also in $LOGDIR):"
  python "$CAND" --help 2>&1 | tee "$LOGDIR/agg_help.txt" || true
  log ""
  log "FATAL(soft): cannot infer flags safely. Relaunch with, e.g.:"
  log "  AGG_CMD_TEMPLATE=\"python $CAND --variable {VAR} --year {YEAR} --outdir {OUT}\" \\"
  log "    bash scripts/recheck_aggregates.sh"
  log "Placeholders {VAR} {YEAR} {OUT} are substituted per run."
  exit 1
fi

# ---------------- 1. recompute per variable-year ---------------------
for Y in $YEARS; do
  for V in $VARS; do
    CMD="${AGG_CMD_TEMPLATE//\{VAR\}/$V}"
    CMD="${CMD//\{YEAR\}/$Y}"
    CMD="${CMD//\{OUT\}/$NEWDIR}"
    log ">>> [1] $V $Y :: $CMD"
    eval "$CMD" 2>&1 | tee "$LOGDIR/agg_${Y}_${V}.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: $V $Y failed"; exit 1; }
  done
done

# ---------------- 2. diff against originals at reported precision ----
log ">>> [2] diff vs originals"
python scripts/compare_aggregate_recheck.py \
  --old-dir "${ORIG_DIR:-$REPO/outputs}" --new-dir "$NEWDIR" \
  --vars $VARS --years $YEARS 2>&1 | tee "$LOGDIR/verdict.txt"
log "VERDICT written to $LOGDIR/verdict.txt -- paste it back."
