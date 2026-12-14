#!/usr/bin/env bash
# ============================================================================
# FOCUSED FULL-YEAR 2024 EVAL  --  seasonal-bias arbiter
# ============================================================================
# The quick 4-week 2024 pass flagged that the 3-year HRRR models for temperature
# (and, more weakly, dew point / RH) carry a SEASONAL BIAS SWING (e.g. T HRRR
# DJF -0.55, JJA +0.56) absent from the baseline, flipping T's aggregate from a
# win to a loss. A 4-week sample can exaggerate exactly this. The full year
# (8784 h) is the arbiter: does the seasonal bias survive, or wash out?
#
# Runs ONLY the four affected variables, base + HRRR, FULL-YEAR 2024 (no --quick,
# no test year, no fetch dependency). Two evals at a time, one per A6000.
# Resumable: existing reports are skipped.
#
# After it finishes (or any time), summarize with:
#     python scripts/diagnose_seasonal_bias.py
#
# Usage:
#   bash scripts/run_eval_seasonal_check.sh           # launch detached
#   bash scripts/run_eval_seasonal_check.sh --status
#   tmux attach -t evalseason
#
# Reports: outputs/reports/loo_<var>_2024-01-01_2025-01-01_<model>.json
# Logs:    logs/seasoncheck_<var>_<model>.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="evalseason"
# only the four variables whose 2024-quick result moved against the 2023 finding
VARS=(air_temperature dew_point relative_humidity station_pressure)
S="$EVAL_VAL_START"; E="$EVAL_VAL_END"   # 2024 full year

report_path() { echo "$REPORT_DIR/loo_${1}_${S}_${E}_${2}.json"; }   # var, model

if [[ "${1:-}" == "--status" ]]; then
  echo "Focused full-year 2024 eval status:"
  printf "  %-20s %-10s %-10s\n" "variable" "base" "hrrr"
  for V in "${VARS[@]}"; do
    b=$([[ -f "$(report_path "$V" base)" ]] && echo done || echo PENDING)
    h=$([[ -f "$(report_path "$V" hrrr)" ]] && echo done || echo PENDING)
    printf "  %-20s %-10s %-10s\n" "$V" "$b" "$h"
  done
  exit 0
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"; exit 1
fi

# HRRR coverage for 2024 must be complete (it is: 2021-2024 verified 100%).
HRRR_OK=1
echo "Preflight: HRRR coverage for 2024..."
hrrr_coverage 2024-01-01 2025-01-01 || HRRR_OK=0
[[ $HRRR_OK -eq 0 ]] && echo "  2024 HRRR incomplete -> HRRR evals skipped (unexpected; check the cube)."

# queue jobs (skip ones already reported, or with a missing checkpoint)
JOBS=()
queue() {  # var model
  local V="$1" M="$2"
  local ck="$CKPT_DIR/unet_${V}_${TAG}_${M}.pt"
  local rp; rp="$(report_path "$V" "$M")"
  [[ -f "$rp" ]] && { echo "  [skip] $V $M already evaluated"; return 0; }
  [[ -f "$ck" ]] || { echo "  [skip] $V $M checkpoint missing ($ck)"; return 0; }
  [[ "$M" == "hrrr" && $HRRR_OK -eq 0 ]] && return 0
  JOBS+=("$V|$M")
}
for V in "${VARS[@]}"; do queue "$V" base; queue "$V" hrrr; done

if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "Nothing to run (all reports present or checkpoints missing)."
  bash "$HERE/run_eval_seasonal_check.sh" --status
  exit 0
fi

JOBLIST="$(printf '%s\n' "${JOBS[@]}")"
read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "######## FOCUSED FULL-YEAR 2024 EVAL START \$(date) ########"
echo "variables: ${VARS[*]}  (base+hrrr, full year, 2 concurrent)"
echo "jobs: ${#JOBS[@]}"

run_one() {  # gpu var model
  local G="\$1" V="\$2" M="\$3"
  local ck="$CKPT_DIR/unet_\${V}_${TAG}_\${M}.pt"
  local lg="$LOG_DIR/seasoncheck_\${V}_\${M}.log"
  echo "[gpu\$G] full-year eval \$V \$M"
  CUDA_VISIBLE_DEVICES=\$G $PY scripts/evaluate_leave_station_out.py \
    --variable \$V --checkpoint "\$ck" --start $S --end $E \
    --report-tag \$M > "\$lg" 2>&1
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

echo "######## FOCUSED EVAL DONE \$(date) ########"
echo "Now summarize the seasonal-bias question:"
echo "   $PY scripts/diagnose_seasonal_bias.py"
$PY scripts/diagnose_seasonal_bias.py || true
EOF

RUNFILE="$LOG_DIR/.evalseason_plan.sh"
printf '%s\n' "$SEQ" > "$RUNFILE"; chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(eval finished - press enter to close)'; read"

echo "Launched focused full-year 2024 eval in tmux '$SESSION'."
echo "  Jobs: ${#JOBS[@]} (2 concurrent, one per GPU)"
echo "  Watch:  tmux attach -t $SESSION"
echo "  Status: bash scripts/run_eval_seasonal_check.sh --status"
echo "  Kill:   tmux kill-session -t $SESSION"
echo ""
echo "Full-year LOO ~6h/model; 8 models / 2 GPUs ~= 4 paired slots ~= ~24h."
echo "When done it auto-runs scripts/diagnose_seasonal_bias.py (run it anytime)."
