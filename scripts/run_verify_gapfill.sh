#!/usr/bin/env bash
# run_verify_gapfill.sh - Part B 5c: gap-fill verification campaign.
# Run from the repo root:  bash scripts/run_verify_gapfill.sh
# Self-launches into detached tmux session 'gapfill_verif'. Monitor with EITHER:
#     tmux attach -t gapfill_verif
#     tail -f outputs/logs/gapfill_verif/orchestrator.log
#
# Sequence:
#   0. PRE-FLIGHT: pinned-cache signature, checkpoint + conformal presence,
#      GATE 1 REPORT (n_strata / strata_edges from checkpoints/conformal.json).
#   1. SMOKE: plan+inject ~8 gaps on a contiguous 3-month slice of the pinned
#      cache, run the SHIPPED filler on the slice, score; gate on the router
#      cross-tab being populated and type-C fills finite.
#   2. FULL: plan (default 19 per class-duration-season cell ~ 600 gaps),
#      inject on the FULL cache, one production-scale filler run, score.
# Outputs: results_partb/gapfill_verif/{gap_plan.csv, truth.parquet,
#   router_crosstab.csv, table4_metrics.csv} (smoke under .../smoke/).
set -euo pipefail

SESSION=gapfill_verif
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    exit 1
  fi
  mkdir -p outputs/logs/gapfill_verif
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/gapfill_verif/orchestrator.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/gapfill_verif/orchestrator.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

CACHE=data/cache/stations.parquet          # PINNED corrected cache (gate 0)
OUT=results_partb/gapfill_verif
SMOKE_OUT=$OUT/smoke
LOG_DIR=outputs/logs/gapfill_verif
PER_CELL=19
mkdir -p "$OUT" "$SMOKE_OUT" "$LOG_DIR"

# --------------------------- 0. PRE-FLIGHT -----------------------------------
echo "=== PRE-FLIGHT ==="
for f in "$CACHE" checkpoints/csdi_86stn_3yr_s72_e60.pt checkpoints/conformal.json \
         data/processed/csdi_tensors/csdi_norm_stats.npz scripts/fill_gaps_csdi.py \
         scripts/verify_gapfill.py; do
  [ -e "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
STALE=$(pgrep -f "fill_gaps_csdi.py|verify_gapfill.py" || true)
[ -z "$STALE" ] || { echo "ERROR: stale process(es): $STALE" >&2; exit 1; }
echo "--- GATE 1 REPORT (conformal stratification actually shipped) ---"
python - <<'PY'
import json
d = json.load(open("checkpoints/conformal.json"))
edges = d.get("strata_edges", {})
print(f"  alpha={d.get('alpha')} n_strata={d.get('n_strata', 1)} "
      f"named={d.get('_named', False)}")
print(f"  strata_edges lengths: { {k: len(v) for k, v in edges.items()} }")
print("  -> record in PARTB_EVAL_NOTES: what SHIPPED is what gets reported.")
PY

# --------------------------- 1. SMOKE ----------------------------------------
# Contiguous slice (spring 2025) so the shipped filler runs cheaply; per-cell 1
# yields a handful of gaps across the classes present in the slice's seasons.
echo "=== SMOKE: plan + inject on 2025-03-01..2025-06-01 slice ==="
python scripts/verify_gapfill.py plan --cache "$CACHE" --outdir "$SMOKE_OUT" \
    --per-cell 1 --t-min 2025-03-01 --t-max 2025-06-01 \
    2>&1 | tee "$LOG_DIR/smoke_plan.log"
python scripts/verify_gapfill.py inject --cache "$CACHE" --outdir "$SMOKE_OUT" \
    --t-min 2025-03-01 --t-max 2025-06-01 \
    2>&1 | tee "$LOG_DIR/smoke_inject.log"

echo "=== SMOKE: shipped filler on the slice ==="
python scripts/fill_gaps_csdi.py \
    --in-cache  "$SMOKE_OUT/sandbox_cache.parquet" \
    --out-cache "$SMOKE_OUT/sandbox_gapfilled.parquet" \
    2>&1 | tee "$LOG_DIR/smoke_fill.log"

echo "=== SMOKE: score ==="
python scripts/verify_gapfill.py score --cache "$CACHE" --outdir "$SMOKE_OUT" \
    2>&1 | tee "$LOG_DIR/smoke_score.log"
if ! grep -q "router cross-tab" "$LOG_DIR/smoke_score.log"; then
  echo "ERROR: smoke score produced no router cross-tab; inspect logs." >&2
  exit 1
fi
echo "=== SMOKE DONE: review $SMOKE_OUT/table4_metrics.csv and the cross-tab"
echo "    in $LOG_DIR/smoke_score.log BEFORE trusting the full campaign; the"
echo "    full run continues now (kill the session if the smoke looks wrong)."

# --------------------------- 2. FULL CAMPAIGN --------------------------------
echo "=== FULL: plan (per-cell $PER_CELL) + inject on the full cache ==="
python scripts/verify_gapfill.py plan --cache "$CACHE" --outdir "$OUT" \
    --per-cell "$PER_CELL" 2>&1 | tee "$LOG_DIR/full_plan.log"
python scripts/verify_gapfill.py inject --cache "$CACHE" --outdir "$OUT" \
    2>&1 | tee "$LOG_DIR/full_inject.log"

echo "=== FULL: shipped filler on the full sandbox (production-scale run) ==="
python scripts/fill_gaps_csdi.py \
    --in-cache  "$OUT/sandbox_cache.parquet" \
    --out-cache "$OUT/sandbox_gapfilled.parquet" \
    2>&1 | tee "$LOG_DIR/full_fill.log"

echo "=== FULL: score ==="
python scripts/verify_gapfill.py score --cache "$CACHE" --outdir "$OUT" \
    2>&1 | tee "$LOG_DIR/full_score.log"

echo "=== ALL DONE ==="
echo "Table 4 inputs: $OUT/table4_metrics.csv | router: $OUT/router_crosstab.csv"
