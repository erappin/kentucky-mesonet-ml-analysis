#!/usr/bin/env bash
# ============================================================================
# CALIBRATION INPUT SET  --  full-year 2024 LOO with per-prediction dump
# ============================================================================
# Produces the 2024 prediction parquets that bias_correct.py needs as its
# calibration set. Two groups of work, both covered here:
#   * the FIVE not-yet-evaluated variables (wind_u, wind_v, solar_radiation,
#     precip, wind_gust_5min) -> scored + dumped.
#   * the FOUR already-scored variables (air_temperature, dew_point,
#     relative_humidity, station_pressure) -> re-run ONLY to produce their
#     missing parquets (they were evaluated before --dump-predictions existed;
#     there is no prediction cache, so a re-run is the only way to get the rows).
#
# RESUMABLE ON PARQUET EXISTENCE (not JSON): a variable/model whose parquet
# already exists is skipped, so the four done vars are the only re-runs and
# nothing is repeated once its parquet is on disk. base + HRRR, full-year 2024,
# two evals at a time (one per A6000).
#
# After it finishes, fit/check the seasonal correction honestly within 2024:
#     python scripts/bias_correct.py \
#       --calib outputs/reports/preds_air_temperature_2024-01-01_2025-01-01_hrrr.parquet \
#       --self-split
# and the real calibrate-2024/apply-2025 once the 2025 test parquets exist.
#
# Usage:
#   bash scripts/run_eval_calib_2024.sh              # all 9, base+hrrr
#   bash scripts/run_eval_calib_2024.sh --remaining  # only the 5 new vars
#   bash scripts/run_eval_calib_2024.sh --status
#   tmux attach -t evalcalib
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="evalcalib"
S="$EVAL_VAL_START"; E="$EVAL_VAL_END"   # 2024 full year

REMAINING=(wind_u wind_v solar_radiation precip wind_gust_5min)
DONE_FOUR=(air_temperature dew_point relative_humidity station_pressure)
if [[ "${1:-}" == "--remaining" ]]; then
  VARS=("${REMAINING[@]}")
else
  VARS=("${REMAINING[@]}" "${DONE_FOUR[@]}")
fi

# gate on the PARQUET (the new artifact), not the JSON report
pred_path() { echo "$REPORT_DIR/preds_${1}_${S}_${E}_${2}.parquet"; }   # var, model

if [[ "${1:-}" == "--status" ]]; then
  echo "Calibration-input (2024 parquet) status:"
  printf "  %-20s %-10s %-10s\n" "variable" "base" "hrrr"
  for V in "${REMAINING[@]}" "${DONE_FOUR[@]}"; do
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

HRRR_OK=1
echo "Preflight: HRRR coverage for 2024..."
hrrr_coverage 2024-01-01 2025-01-01 || HRRR_OK=0
[[ $HRRR_OK -eq 0 ]] && echo "  2024 HRRR incomplete -> HRRR evals skipped (unexpected)."

JOBS=()
queue() {  # var model
  local V="$1" M="$2"
  local ck="$CKPT_DIR/unet_${V}_${TAG}_${M}.pt"
  local pp; pp="$(pred_path "$V" "$M")"
  # Treat a parquet as "done" only if it is non-trivially sized (a truncated or
  # zero-byte dump from an interrupted run should be re-done, not skipped). A
  # full-year LOO parquet is tens of MB; <1 MB is almost certainly partial.
  if [[ -f "$pp" ]]; then
    local kb; kb=$(du -k "$pp" 2>/dev/null | cut -f1)
    if [[ "${kb:-0}" -ge 1024 ]]; then
      echo "  [skip] $V $M parquet present (${kb} KB)"; return 0
    else
      echo "  [redo] $V $M parquet looks partial (${kb} KB) -> re-running"
      rm -f "$pp"
    fi
  fi
  [[ -f "$ck" ]] || { echo "  [skip] $V $M checkpoint missing"; return 0; }
  [[ "$M" == "hrrr" && $HRRR_OK -eq 0 ]] && return 0
  JOBS+=("$V|$M")
}
for V in "${VARS[@]}"; do queue "$V" base; queue "$V" hrrr; done

if [[ ${#JOBS[@]} -eq 0 ]]; then
  echo "Nothing to run (all parquets present or checkpoints missing)."
  bash "$HERE/run_eval_calib_2024.sh" --status
  exit 0
fi

JOBLIST="$(printf '%s\n' "${JOBS[@]}")"
read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "######## CALIBRATION-INPUT 2024 EVAL START \$(date) ########"
echo "jobs: ${#JOBS[@]}  (base+hrrr, full year, --dump-predictions, 2 concurrent)"

run_one() {  # gpu var model
  local G="\$1" V="\$2" M="\$3"
  local ck="$CKPT_DIR/unet_\${V}_${TAG}_\${M}.pt"
  local lg="$LOG_DIR/calib2024_\${V}_\${M}.log"
  echo "[gpu\$G] full-year eval+dump \$V \$M"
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

echo "######## CALIBRATION-INPUT 2024 EVAL DONE \$(date) ########"
bash "$HERE/run_eval_calib_2024.sh" --status
echo
echo "Parquets written to outputs/reports/preds_<var>_${S}_${E}_<model>.parquet"
echo "Honest in-year check, e.g.:"
echo "  $PY scripts/bias_correct.py --calib outputs/reports/preds_air_temperature_${S}_${E}_hrrr.parquet --self-split"
EOF

RUNFILE="$LOG_DIR/.evalcalib_plan.sh"
printf '%s\n' "$SEQ" > "$RUNFILE"; chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(eval finished - press enter to close)'; read"

echo "Launched calibration-input 2024 eval in tmux '$SESSION'."
echo "  Jobs: ${#JOBS[@]} (2 concurrent, one per GPU)"
echo "  Watch:  tmux attach -t $SESSION"
echo "  Status: bash scripts/run_eval_calib_2024.sh --status"
echo "  Kill:   tmux kill-session -t $SESSION"
echo ""
echo "Full-year LOO ~6h/model; with 2-GPU parallelism ~3h per pair."
echo "Resumable on parquet existence: rerun any time, only missing parquets are produced."
