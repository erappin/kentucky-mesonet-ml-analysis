#!/usr/bin/env bash
# run_precipfix_campaign.sh -- corrected-precipitation campaign, end to end.
#
# Sequence (house pattern: tmux self-wrap, conda guard, hard gates,
# everything logged):
#   K.  kill any stale csdi_fill tmux session
#   0.  apply patch_resampler_coverage.py (idempotent) + config path gate
#   1.  protect the current cache (versioned copy, skip if present)
#   2.  rebuild the hourly cache (auto-detect the run_pipeline command,
#       or use REBUILD_CMD="..." to name it explicitly)
#   3.  GATE: per-variable validity diff old vs new. Proceed only if
#       precip drops within the diagnosed window, the five mean
#       variables are untouched, and wind/gust move only slightly down.
#   4.  full refill on the corrected cache (run_fill_gaps.sh runs
#       inline here since we are already inside tmux)
#   5.  version the output as stations_gapfilled_v2_precipfix.parquet
#   6.  repoint export_gap_taxonomy.py at v2 and regenerate the table
#
# Usage:
#   bash scripts/run_precipfix_campaign.sh
#   REBUILD_CMD="python scripts/run_pipeline.py build-cache" \
#     bash scripts/run_precipfix_campaign.sh      # if autodetect fails

set -u

REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="precipfix"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/precipfix_${STAMP}"
CACHE="$REPO/data/cache/stations.parquet"
CACHE_BAK="$REPO/data/cache/stations_v1_pre_precipfix.parquet"
FILL_OUT="$REPO/data/processed/stations_gapfilled.parquet"
FILL_V2="$REPO/data/processed/stations_gapfilled_v2_precipfix.parquet"

# ---------------- K. stale session cleanup (before self-wrap) --------
if tmux has-session -t csdi_fill 2>/dev/null; then
  echo ">>> killing stale tmux session csdi_fill"
  tmux kill-session -t csdi_fill
fi

if [ -z "${TMUX:-}" ] && [ -z "${PFX_WRAPPED:-}" ]; then
  echo ">>> launching in tmux session '$SESSION' (attach: tmux attach -t $SESSION)"
  exec tmux new-session -s "$SESSION" \
    "PFX_WRAPPED=1 REBUILD_CMD='${REBUILD_CMD:-}' bash '$0' $*; \
     echo; echo '=== precipfix campaign finished; press enter to close ==='; read"
fi

set +u
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mesonet-interp
set -u
[ "$CONDA_DEFAULT_ENV" = "mesonet-interp" ] || { echo "FATAL: env"; exit 1; }
cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
log() { echo "$@" | tee -a "$LOGDIR/campaign.log"; }

log "============================================================"
log " PRECIPFIX CAMPAIGN  $STAMP   logs -> $LOGDIR"
log "============================================================"

# ---------------- 0. patch + config gates ----------------------------
log ">>> [0] resampler patch + config gates"
python scripts/patch_resampler_coverage.py 2>&1 | tee "$LOGDIR/p0_patch.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: patch failed"; exit 1; }
if grep -rq "/Users/erappin" config/ 2>/dev/null; then
  log "FATAL: config/ still contains Mac paths (/Users/erappin...)."
  log "  Fix mesonet_csv_dir / station_metadata_csv to server paths"
  log "  before rebuilding, or the ingest will read nothing."
  exit 1
fi

# ---------------- 1. protect the current cache -----------------------
if [ -f "$CACHE_BAK" ]; then
  log ">>> [1] cache backup already exists, keeping it"
else
  cp "$CACHE" "$CACHE_BAK"
  log ">>> [1] cache protected -> $CACHE_BAK"
fi

# ---------------- 2. rebuild the cache -------------------------------
log ">>> [2] cache rebuild"
if [ -z "${REBUILD_CMD:-}" ]; then
  HELP="$(python scripts/run_pipeline.py --help 2>&1 || true)"
  echo "$HELP" > "$LOGDIR/run_pipeline_help.txt"
  CMD_NAME="$(echo "$HELP" | grep -oE '\b(build-cache|ingest|build-station-cache|prepare-data|qc|load-stations|cache)\b' | head -1 || true)"
  if [ -n "$CMD_NAME" ]; then
    REBUILD_CMD="python scripts/run_pipeline.py $CMD_NAME"
    log "  autodetected rebuild command: $REBUILD_CMD"
  else
    log "FATAL: could not autodetect the cache-rebuild command."
    log "  See $LOGDIR/run_pipeline_help.txt for available commands, then:"
    log "  REBUILD_CMD=\"python scripts/run_pipeline.py <cmd>\" bash $0"
    exit 1
  fi
fi
MTIME_BEFORE=$(stat -c %Y "$CACHE")
eval "$REBUILD_CMD" 2>&1 | tee "$LOGDIR/p2_rebuild.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: rebuild failed; see p2 log"; exit 1; }
MTIME_AFTER=$(stat -c %Y "$CACHE")
[ "$MTIME_AFTER" -gt "$MTIME_BEFORE" ] || {
  log "FATAL: $CACHE was not rewritten by the rebuild command."
  log "  The command may write elsewhere; check p2_rebuild.log."
  exit 1
}

# ---------------- 3. GATE: validity diff -----------------------------
log ">>> [3] validity diff gate (old vs new)"
python - <<'EOF' 2>&1 | tee "$LOGDIR/p3_diff.log"
import sys
import polars as pl
old = (pl.scan_parquet("data/cache/stations_v1_pre_precipfix.parquet")
       .group_by("variable").agg(old_valid=pl.col("is_valid").sum(),
                                 old_n=pl.len()).collect())
new = (pl.scan_parquet("data/cache/stations.parquet")
       .group_by("variable").agg(new_valid=pl.col("is_valid").sum(),
                                 new_n=pl.len()).collect())
d = (old.join(new, on="variable")
        .with_columns(delta=pl.col("new_valid").cast(pl.Int64)
                       - pl.col("old_valid").cast(pl.Int64))
        .sort("variable"))
print(d)
row = {r["variable"]: r for r in d.iter_rows(named=True)}
fails = []
pd_ = row.get("precip", {}).get("delta", 0)
if not (-12000 <= pd_ <= -6000):
    fails.append(f"precip delta {pd_} outside expected [-12000,-6000] "
                 "(diagnosed ~-8446)")
for v in ["P_sta", "RH", "T", "Td", "swdn"]:
    dv = row.get(v, {}).get("delta", None)
    if dv not in (0, None):
        fails.append(f"{v} delta {dv} != 0 (mean-variable path should be "
                     "untouched)")
for v in ["wd10", "ws10", "wgust"]:
    dv = row.get(v, {}).get("delta", 0) or 0
    if dv > 0 or dv < -60000:
        fails.append(f"{v} delta {dv} implausible for the new coverage "
                     "threshold")
if fails:
    print("GATE FAILED:")
    for f in fails: print("  -", f)
    sys.exit(1)
print("GATE PASSED")
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: diff gate failed -- investigate before refilling"; exit 1; }

# ---------------- 4. refill on the corrected cache -------------------
log ">>> [4] full refill (smoke gate inside run_fill_gaps.sh)"
bash scripts/run_fill_gaps.sh 2>&1 | tee "$LOGDIR/p4_refill.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: refill failed; see p4 log"; exit 1; }

# ---------------- 5. version the output ------------------------------
cp "$FILL_OUT" "$FILL_V2"
log ">>> [5] output versioned -> $FILL_V2"

# ---------------- 6. taxonomy re-export ------------------------------
log ">>> [6] taxonomy export against v2"
sed -i 's/stations_gapfilled_v1_20260731.parquet/stations_gapfilled_v2_precipfix.parquet/' \
  scripts/export_gap_taxonomy.py
python scripts/export_gap_taxonomy.py 2>&1 | tee "$LOGDIR/p6_taxonomy.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "FATAL: taxonomy export failed"; exit 1; }

log "============================================================"
log " PRECIPFIX CAMPAIGN COMPLETE $(date +%F\ %T)"
log " new taxonomy: data/processed/taxonomy/gap_taxonomy_table.txt"
log " paste the table for the v12 manuscript update."
log "============================================================"
