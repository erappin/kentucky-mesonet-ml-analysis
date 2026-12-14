#!/usr/bin/env bash
# ============================================================================
# PHASE B1 — LightGBM level-0 member: train + LOO-predict, in tmux
# ============================================================================
# Runs, per variable, the three steps from the validated workflow:
#   (0) SMOKE TEST  — 48-h train; HARD GATE. If it fails (dataset path, missing
#       elevation, feature mismatch) the run STOPS before any full train.
#   (1) TRAIN       — 2021-2023, --train-stride 6 (trees need far fewer than
#       hourly), writes models/lightgbm/lgbm_<var>.txt (+ _qNN for quantile vars).
#   (2) PREDICT     — full-resolution LOO on 2024 (for the ridge stacker) and
#       2025 (test), writes preds_<var>_<start>_<end>_lgbm.parquet.
#
# Resumable: a variable whose 2024 AND 2025 pred parquets exist is skipped.
# Stop-on-fail: any failing step aborts the whole sequence (LightGBM members
# must all exist and be consistent before the stacker can run).
#
# Usage:
#   bash scripts/run_lightgbm_b1.sh                     # default: air_temperature
#   bash scripts/run_lightgbm_b1.sh air_temperature dew_point station_pressure
#   bash scripts/run_lightgbm_b1.sh --all               # all 9 variables
#   bash scripts/run_lightgbm_b1.sh --status
#   tmux attach -t lgbmb1
#
# Models -> models/lightgbm/    Preds -> outputs/reports/    Logs -> logs/lgbm_*.log
# ============================================================================

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HOME/mesonet_interpolation"
PY="python"
SESSION="lgbmb1"
LOG_DIR="$ROOT/logs"
REPORT_DIR="$ROOT/outputs/reports"
MODEL_DIR="$ROOT/models/lightgbm"
mkdir -p "$LOG_DIR" "$REPORT_DIR" "$MODEL_DIR"

ALL_VARS=(air_temperature dew_point relative_humidity station_pressure \
          solar_radiation wind_u wind_v precip wind_gust_5min)
TRAIN_STRIDE=6      # subsample training hours; prediction is always full-resolution
SMOKE_HOURS=48      # smoke-test gate length

pred_path() { echo "$REPORT_DIR/preds_${1}_${2}-01-01_$(( $2 + 1 ))-01-01_lgbm.parquet"; }

# ---- arg parsing ----
if [[ "${1:-}" == "--status" ]]; then
  echo "Phase B1 LightGBM status:"
  printf "  %-20s %-8s %-10s %-10s\n" "variable" "model" "pred2024" "pred2025"
  for V in "${ALL_VARS[@]}"; do
    m=$([[ -f "$MODEL_DIR/lgbm_${V}.txt" || -f "$MODEL_DIR/lgbm_${V}_q50.txt" ]] && echo done || echo ----)
    p24=$([[ -f "$(pred_path "$V" 2024)" ]] && echo done || echo ----)
    p25=$([[ -f "$(pred_path "$V" 2025)" ]] && echo done || echo ----)
    printf "  %-20s %-8s %-10s %-10s\n" "$V" "$m" "$p24" "$p25"
  done
  exit 0
fi

if [[ "${1:-}" == "--all" ]]; then
  VARS=("${ALL_VARS[@]}")
elif [[ $# -ge 1 ]]; then
  VARS=("$@")
else
  VARS=(air_temperature)
fi

cd "$ROOT"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"; exit 1
fi

# Confirm the env is the right one (a stale (base) launch bit us before).
if [[ "${CONDA_DEFAULT_ENV:-}" != "mesonet-interp" ]]; then
  echo "WARNING: CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-unset}', expected 'mesonet-interp'."
  echo "Activate it first:  conda activate mesonet-interp"
  exit 1
fi

VARLIST="$(printf '%s ' "${VARS[@]}")"
read -r -d '' PLAN <<EOF || true
set -e
cd "$ROOT"
echo "######## PHASE B1 (LightGBM) START \$(date) ########"
echo "variables: $VARLIST"

for V in $VARLIST; do
  P24="$REPORT_DIR/preds_\${V}_2024-01-01_2025-01-01_lgbm.parquet"
  P25="$REPORT_DIR/preds_\${V}_2025-01-01_2026-01-01_lgbm.parquet"
  if [[ -f "\$P24" && -f "\$P25" ]]; then
    echo "==== [skip] \$V (2024+2025 preds present) ===="
    continue
  fi
  echo "==== \$V  \$(date) ===="

  # (0) SMOKE GATE -------------------------------------------------------
  sg="$LOG_DIR/lgbm_\${V}_smoke.log"
  echo "[\$V] smoke test ($SMOKE_HOURS h) -> \$sg"
  if ! $PY scripts/lightgbm_interp.py --mode train --variable \$V \
        --max-hours $SMOKE_HOURS > "\$sg" 2>&1; then
    echo "[FAIL] \$V smoke test failed — see \$sg. Aborting (fix before full run)."
    tail -n 15 "\$sg"
    exit 1
  fi
  echo "[\$V] smoke OK"

  # (1) TRAIN ------------------------------------------------------------
  tg="$LOG_DIR/lgbm_\${V}_train.log"
  echo "[\$V] train 2021-2023 (stride $TRAIN_STRIDE) -> \$tg"
  if ! $PY scripts/lightgbm_interp.py --mode train --variable \$V \
        --train-stride $TRAIN_STRIDE > "\$tg" 2>&1; then
    echo "[FAIL] \$V train failed — see \$tg."; tail -n 15 "\$tg"; exit 1
  fi
  echo "[\$V] train done"

  # (2) PREDICT 2024 then 2025 ------------------------------------------
  for Y in 2024 2025; do
    pg="$LOG_DIR/lgbm_\${V}_pred\${Y}.log"
    echo "[\$V] predict \$Y (LOO, full-res) -> \$pg"
    if ! $PY scripts/lightgbm_interp.py --mode predict --variable \$V \
          --year \$Y > "\$pg" 2>&1; then
      echo "[FAIL] \$V predict \$Y failed — see \$pg."; tail -n 15 "\$pg"; exit 1
    fi
    echo "[\$V] predict \$Y done: \$(grep -o 'n=[0-9,]*, RMSE=[0-9.]*, bias=[-+0-9.]*' "\$pg" | tail -1)"
  done
  echo "==== \$V COMPLETE ===="
done

echo "######## PHASE B1 DONE \$(date) ########"
bash "$HERE/run_lightgbm_b1.sh" --status
echo
echo "==== LEVEL-0 SCORECARD (LightGBM vs U-Net) ===="
$PY scripts/score_level0.py --year 2024 --year2 2025 || \
  echo "(scorecard failed -- run 'python scripts/score_level0.py' manually)"
EOF

RUNFILE="$LOG_DIR/.lgbmb1_plan.sh"
printf '%s\n' "$PLAN" > "$RUNFILE"; chmod +x "$RUNFILE"
tmux new-session -d -s "$SESSION" "bash '$RUNFILE'; echo; echo '(B1 finished — press enter to close)'; read"

echo "Launched Phase B1 (LightGBM) in tmux '$SESSION'."
echo "  Variables: $VARLIST"
echo "  Smoke gate: $SMOKE_HOURS h (hard stop on failure)  |  train stride: $TRAIN_STRIDE"
echo "  Watch:   tmux attach -t $SESSION        (detach: Ctrl-b then d)"
echo "  Status:  bash scripts/run_lightgbm_b1.sh --status"
echo "  Tail:    tail -f logs/lgbm_${VARS[0]}_train.log"
echo "  Kill:    tmux kill-session -t $SESSION"
echo ""
echo "Sequence per variable: smoke gate -> train(2021-2023) -> predict 2024 -> predict 2025."
echo "Stops on the first failure so a bad dataset/feature path can't cascade."
