#!/usr/bin/env bash
# ============================================================================
# FINAL 3-YEAR EVALUATION PACKAGE  (publication numbers)
# ============================================================================
# Leave-station-out evaluation of the 3-year-trained models on the VALIDATION
# year (2024) and the TEST year (2025), for both baseline and HRRR stacks.
# Produces the base-vs-HRRR comparison table per variable per year.
#
# This is the expensive stage. Two optimizations:
#   * GPU PARALLELISM: two evaluations run concurrently, one pinned to each
#     A6000 (CUDA_VISIBLE_DEVICES), ~halving wall time.
#   * RESUMABLE: each eval writes a tagged JSON report; existing reports are
#     skipped on rerun.
#
# Prerequisites:
#   * 3-year checkpoints exist (run_train_3yr.sh finished for that model).
#   * TEST-year HRRR evals need 2025 HRRR in the cube (run_fetch_2025.sh).
#     If 2025 HRRR is incomplete, test-year HRRR evals are SKIPPED & reported.
#
# Usage:
#   bash scripts/run_eval_3yr.sh                 # full-year 2024 + 2025, base+hrrr
#   bash scripts/run_eval_3yr.sh --quick         # 4-week seasonal sample (sanity)
#   bash scripts/run_eval_3yr.sh --val-only      # 2024 only
#   bash scripts/run_eval_3yr.sh --test-only     # 2025 only
#   bash scripts/run_eval_3yr.sh --status
#   tmux attach -t eval3yr
#
# Reports: outputs/reports/loo_<var>_<start>_<end>_<model>.json
# Logs:    logs/final3yr_<var>_eval_<model>_<year>.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="eval3yr"
QUICK=""; QSUFFIX=""
DO_VAL=1; DO_TEST=1
for a in "$@"; do
  case "$a" in
    --quick) QUICK="--quick"; QSUFFIX="_quick" ;;
    --val-only) DO_TEST=0 ;;
    --test-only) DO_VAL=0 ;;
  esac
done

# report path the evaluator will write, given var/model/year (must mirror the
# evaluator's naming: loo_<var>_<start>_<end>_<tag><quick?>.json)
report_path() {  # var, model, start, end
  echo "$REPORT_DIR/loo_${1}_${3}_${4}_${2}${QSUFFIX}.json"
}

if [[ "${1:-}" == "--status" ]]; then
  echo "Final 3-year eval status (quick=${QUICK:-no}):"
  printf "  %-22s %-12s %-12s %-12s %-12s\n" "variable" "2024-base" "2024-hrrr" "2025-base" "2025-hrrr"
  for V in "${VARIABLES[@]}"; do
    vb=$([[ -f "$(report_path "$V" base "$EVAL_VAL_START" "$EVAL_VAL_END")" ]] && echo done || echo PENDING)
    vh=$([[ -f "$(report_path "$V" hrrr "$EVAL_VAL_START" "$EVAL_VAL_END")" ]] && echo done || echo PENDING)
    tb=$([[ -f "$(report_path "$V" base "$EVAL_TEST_START" "$EVAL_TEST_END")" ]] && echo done || echo PENDING)
    th=$([[ -f "$(report_path "$V" hrrr "$EVAL_TEST_START" "$EVAL_TEST_END")" ]] && echo done || echo PENDING)
    printf "  %-22s %-12s %-12s %-12s %-12s\n" "$V" "$vb" "$vh" "$tb" "$th"
  done
  exit 0
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"; exit 1
fi

# coverage gates for HRRR evals
HRRR_VAL_OK=1; HRRR_TEST_OK=1
echo "Preflight: HRRR coverage for eval years..."
hrrr_coverage 2024-01-01 2025-01-01 || HRRR_VAL_OK=0
hrrr_coverage 2025-01-01 2026-01-01 || HRRR_TEST_OK=0
[[ $HRRR_VAL_OK  -eq 0 ]] && echo "  2024 HRRR incomplete -> 2024 HRRR evals skipped."
[[ $HRRR_TEST_OK -eq 0 ]] && echo "  2025 HRRR incomplete -> 2025 HRRR evals skipped (run run_fetch_2025.sh)."

# Build a flat list of eval jobs: "VAR|MODEL|START|END|GPU_NEEDS_HRRR_OK"
JOBS=()
queue() {  # var model start end hrrr_ok_flag
  local V="$1" M="$2" S="$3" E="$4" OK="$5"
  local ck="$CKPT_DIR/unet_${V}_${TAG}_${M}.pt"
  local rp; rp="$(report_path "$V" "$M" "$S" "$E")"
  [[ -f "$rp" ]] && return 0                 # already evaluated
  [[ -f "$ck" ]] || { echo "  [skip] $V $M: checkpoint missing ($ck)"; return 0; }
  [[ "$M" == "hrrr" && "$OK" -eq 0 ]] && return 0   # HRRR cube not ready for this year
  JOBS+=("$V|$M|$S|$E")
}

for V in "${VARIABLES[@]}"; do
  if [[ $DO_VAL -eq 1 ]]; then
    queue "$V" base "$EVAL_VAL_START" "$EVAL_VAL_END" 1
    queue "$V" hrrr "$EVAL_VAL_START" "$EVAL_VAL_END" "$HRRR_VAL_OK"
  fi
  if [[ $DO_TEST -eq 1 ]]; then
    queue "$V" base "$EVAL_TEST_START" "$EVAL_TEST_END" 1
    queue "$V" hrrr "$EVAL_TEST_START" "$EVAL_TEST_END" "$HRRR_TEST_OK"
  fi
done

if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "Nothing to evaluate (all reports present or checkpoints missing). Status:"
  bash "$HERE/run_eval_3yr.sh" --status ${QUICK:+--quick}
  exit 0
fi

# Emit a runner that dispatches jobs two-at-a-time, one per GPU.
JOBLIST="$(printf '%s\n' "${JOBS[@]}")"
read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "######## FINAL 3-YEAR EVAL START \$(date) ########"
echo "jobs queued: ${#JOBS[@]}  (quick=${QUICK:-no}); 2 concurrent, one per GPU"

run_one() {  # gpu var model start end
  local G="\$1" V="\$2" M="\$3" S="\$4" E="\$5"
  local ck="$CKPT_DIR/unet_\${V}_${TAG}_\${M}.pt"
  local lg="$LOG_DIR/final3yr_\${V}_eval_\${M}_\${S%%-*}${QSUFFIX}.log"
  echo "[gpu\$G] eval \$V \$M \$S..\$E"
  CUDA_VISIBLE_DEVICES=\$G $PY scripts/evaluate_leave_station_out.py \
    --variable \$V --checkpoint "\$ck" --start \$S --end \$E \
    --report-tag \$M $QUICK > "\$lg" 2>&1
  echo "[gpu\$G] done \$V \$M \$S"
}

# dispatch two at a time
gpu=0; pids=()
while IFS='|' read -r V M S E; do
  [[ -z "\$V" ]] && continue
  run_one \$gpu "\$V" "\$M" "\$S" "\$E" &
  pids+=(\$!)
  if [[ \$gpu -eq 1 ]]; then wait "\${pids[@]}"; pids=(); gpu=0; else gpu=1; fi
done <<'JOBS_EOF'
$JOBLIST
JOBS_EOF
# wait for any trailing single job
[[ \${#pids[@]} -gt 0 ]] && wait "\${pids[@]}"

echo "######## FINAL 3-YEAR EVAL DONE \$(date) ########"
bash "$HERE/run_eval_3yr.sh" --status ${QUICK:+--quick}
EOF

RUNFILE="$LOG_DIR/.eval3yr_plan.sh"
printf '%s\n' "$SEQ" > "$RUNFILE"
chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(eval finished - press enter to close)'; read"

echo "Launched final 3-year eval in tmux session '$SESSION'."
echo "  Jobs: ${#JOBS[@]} (2 concurrent, one per GPU)"
echo "  Watch:  tmux attach -t $SESSION"
echo "  Status: bash scripts/run_eval_3yr.sh --status ${QUICK:+--quick}"
echo "  Kill:   tmux kill-session -t $SESSION"
echo ""
echo "Resumable: rerun any time; existing JSON reports are skipped."
[[ -z "$QUICK" ]] && echo "Full-year LOO is ~6h/model; with 2-GPU parallelism, ~3h per pair."
echo "Tip: do a '--quick' pass first to sanity-check the 3-year models before the full eval."
