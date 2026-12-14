#!/usr/bin/env bash
# ============================================================================
# 2025 TEST-YEAR EVAL  --  the held-out test set + prediction dump
# ============================================================================
# Full-year 2025 leave-station-out for all nine variables, base + HRRR, with
# --dump-predictions so the TEST parquets exist for the real calibration
# (fit-2024 / apply-2025). Mirrors run_eval_calib_2024.sh exactly, just pointed
# at the 2025 window. 2025 is the HELD-OUT test year: these are the publication
# numbers. The HRRR models require 2025 HRRR in the cube (run_fetch_2025.sh).
#
# Parquet-gated + size-checked resumability, two evals concurrent (one per GPU).
#
# Usage:
#   bash scripts/run_eval_test_2025.sh           # all 9, base+hrrr
#   bash scripts/run_eval_test_2025.sh --status
#   tmux attach -t evaltest
#
# Reports:  outputs/reports/loo_<var>_2025-01-01_2026-01-01_<model>.json
# Parquets: outputs/reports/preds_<var>_2025-01-01_2026-01-01_<model>.parquet
# Logs:     logs/test2025_<var>_<model>.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="evaltest"
S="$EVAL_TEST_START"; E="$EVAL_TEST_END"   # 2025 full year
VARS=("${VARIABLES[@]}")                    # all nine

pred_path() { echo "$REPORT_DIR/preds_${1}_${S}_${E}_${2}.parquet"; }   # var, model

if [[ "${1:-}" == "--status" ]]; then
  echo "2025 test-year parquet status:"
  printf "  %-20s %-10s %-10s\n" "variable" "base" "hrrr"
  for V in "${VARS[@]}"; do
    b=$([[ -f "$(pred_path "$V" base)" ]] && echo done || echo PENDING)
    h=$([[ -f "$(pred_path "$V" hrrr)" ]] && echo done || echo PENDING)
    printf "  %-20s %-10s %-10s\n" "$V" "$b" "$h"
  done
  exit 0
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"; exit 1
fi

# 2025 HRRR must be present for the HRRR models (this is the test-year fetch).
HRRR_OK=1
echo "Preflight: HRRR coverage for 2025 (test year)..."
if hrrr_coverage 2025-01-01 2026-01-01; then
  echo "  2025 HRRR coverage OK -> HRRR test evals will run."
else
  HRRR_OK=0
  echo "  2025 HRRR INCOMPLETE -> HRRR test evals SKIPPED. Finish run_fetch_2025.sh first."
  echo "  (baseline test evals need no HRRR and will still run.)"
fi

JOBS=()
queue() {  # var model
  local V="$1" M="$2"
  local ck="$CKPT_DIR/unet_${V}_${TAG}_${M}.pt"
  local pp; pp="$(pred_path "$V" "$M")"
  if [[ -f "$pp" ]]; then
    local kb; kb=$(du -k "$pp" 2>/dev/null | cut -f1)
    if [[ "${kb:-0}" -ge 1024 ]]; then
      echo "  [skip] $V $M parquet present (${kb} KB)"; return 0
    else
      echo "  [redo] $V $M parquet looks partial (${kb} KB) -> re-running"; rm -f "$pp"
    fi
  fi
  [[ -f "$ck" ]] || { echo "  [skip] $V $M checkpoint missing"; return 0; }
  [[ "$M" == "hrrr" && $HRRR_OK -eq 0 ]] && return 0
  JOBS+=("$V|$M")
}
for V in "${VARS[@]}"; do queue "$V" base; queue "$V" hrrr; done

if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "Nothing to run (all parquets present or checkpoints missing)."
  bash "$HERE/run_eval_test_2025.sh" --status
  exit 0
fi

JOBLIST="$(printf '%s\n' "${JOBS[@]}")"
read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "######## 2025 TEST-YEAR EVAL START \$(date) ########"
echo "jobs: ${#JOBS[@]}  (base+hrrr, full year 2025, --dump-predictions, 2 concurrent)"

run_one() {  # gpu var model
  local G="\$1" V="\$2" M="\$3"
  local ck="$CKPT_DIR/unet_\${V}_${TAG}_\${M}.pt"
  local lg="$LOG_DIR/test2025_\${V}_\${M}.log"
  echo "[gpu\$G] 2025 eval+dump \$V \$M"
  CUDA_VISIBLE_DEVICES=\$G $PY scripts/evaluate_leave_station_out.py \
    --variable \$V --checkpoint "\$ck" --start $S --end $E \
    --report-tag \$M --dump-predictions > "\$lg" 2>&1
  echo "[gpu\$G] done \$V \$M"
}

gpu=0; pids=()
while IFS='|' read -r V M; do
  [[ -z "\$V" ]] && continue
  run_one \$gpu "\$V" "\$M" &
  pids+=(\$!)
  if [[ \$gpu -eq 1 ]]; then wait "\${pids[@]}"; pids=(); gpu=0; else gpu=1; fi
done <<'JOBS_EOF'
$JOBLIST
JOBS_EOF
[[ \${#pids[@]} -gt 0 ]] && wait "\${pids[@]}"

echo "######## 2025 TEST-YEAR EVAL DONE \$(date) ########"
bash "$HERE/run_eval_test_2025.sh" --status
echo
echo "Test parquets -> outputs/reports/preds_<var>_${S}_${E}_<model>.parquet"
echo "Now run the REAL calibration (fit 2024, apply 2025), e.g.:"
echo "  $PY scripts/bias_correct.py \\\\"
echo "    --calib outputs/reports/preds_air_temperature_${EVAL_VAL_START}_${EVAL_VAL_END}_hrrr.parquet \\\\"
echo "    --test  outputs/reports/preds_air_temperature_${S}_${E}_hrrr.parquet"
EOF

RUNFILE="$LOG_DIR/.evaltest_plan.sh"
printf '%s\n' "$SEQ" > "$RUNFILE"; chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(eval finished - press enter to close)'; read"

echo "Launched 2025 test-year eval in tmux '$SESSION'."
echo "  Jobs: ${#JOBS[@]} (2 concurrent, one per GPU)"
echo "  Watch:  tmux attach -t $SESSION"
echo "  Status: bash scripts/run_eval_test_2025.sh --status"
echo "  Kill:   tmux kill-session -t $SESSION"
echo ""
echo "Full-year LOO ~6h/model; ~18 paired slots / 2 GPUs. Resumable on parquet."
