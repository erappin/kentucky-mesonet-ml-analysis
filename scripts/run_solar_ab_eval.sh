#!/usr/bin/env bash
# run_solar_ab_eval.sh - Part B 5d: paired LOO evaluation of the solar A/B
# arms on 2025, producing Table 5. Run from the repo root AFTER
# run_5d_pipeline.sh finished training:
#     bash scripts/run_solar_ab_eval.sh
# Self-launches into detached tmux session 'solar_ab_eval'. Monitor:
#     tail -f outputs/logs/solar_ab/eval.log
set -euo pipefail

SESSION=solar_ab_eval
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    exit 1
  fi
  mkdir -p outputs/logs/solar_ab
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/solar_ab/eval.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "  tail -f outputs/logs/solar_ab/eval.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

VAR=solar_radiation
START=2025-01-01
END=2026-01-01
LOG_DIR=outputs/logs/solar_ab
REPORTS=outputs/reports
mkdir -p "$LOG_DIR" results_partb/solar_ab

echo "=== ARGV echo: paired LOO eval $VAR $START..$END, arms goesbase/goes ==="

# --------------------------- PRE-FLIGHT --------------------------------------
for f in checkpoints/unet_${VAR}_goesbase.pt checkpoints/unet_${VAR}_goes.pt \
         scripts/evaluate_leave_station_out.py scripts/make_table5.py; do
  [ -e "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
STALE=$(pgrep -f "evaluate_leave_station_out.py|train_unet_ddp.py" || true)
[ -z "$STALE" ] || { echo "ERROR: stale process(es): $STALE" >&2; exit 1; }

echo "=== patch evaluator (idempotent) ==="
python scripts/patch_eval_loo_goes.py

# --------------------------- BOTH ARMS ---------------------------------------
for TAG in goesbase goes; do
  PQ="$REPORTS/preds_${VAR}_${START}_${END}_${TAG}.parquet"
  if [ -s "$PQ" ]; then
    echo "=== ARM $TAG: dump exists, skipping ($PQ) ==="
    continue
  fi
  echo "=== ARM $TAG: LOO evaluation $START..$END ==="
  python -u scripts/evaluate_leave_station_out.py \
      --variable "$VAR" --start "$START" --end "$END" \
      --checkpoint "checkpoints/unet_${VAR}_${TAG}.pt" \
      --report-tag "$TAG" --dump-predictions \
      2>&1 | tee "$LOG_DIR/eval_${TAG}.log"
  [ -s "$PQ" ] || { echo "ERROR: expected dump missing: $PQ" >&2; exit 1; }
done

# --------------------------- TABLE 5 -----------------------------------------
echo "=== TABLE 5 (per-station bias-free, season + seam strata) ==="
python scripts/make_table5.py \
    --a "$REPORTS/preds_${VAR}_${START}_${END}_goesbase.parquet" \
    --b "$REPORTS/preds_${VAR}_${START}_${END}_goes.parquet" \
    --out results_partb/solar_ab/table5.csv \
    2>&1 | tee "$LOG_DIR/table5.log"

echo "=== ALL DONE: results_partb/solar_ab/table5.csv ==="
