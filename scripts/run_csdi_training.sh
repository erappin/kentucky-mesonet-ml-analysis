#!/usr/bin/env bash
# run_csdi_training.sh -- CSDI gap-filler training campaign launcher.
#
# House pattern: self-wraps in tmux (foreground dies on SSH disconnect),
# miniforge activation with the set +u/-u MKL guard, hard env/file gates,
# smoke phase before the expensive phase, everything logged.
#
# Phases:
#   0. --inspect      print real CSDITrainer/CSDIWindowDataset signatures
#   1. --smoke        3 stations, 1 month, 2 epochs  (gate)
#   2. full training  60 epochs, 2021-2023 train / 2024 val
#   3. conformal calibration (inside train_csdi.py, n_strata=10 for
#      precip/gust if calibrate() supports it)
#
# Usage:
#   bash scripts/run_csdi_training.sh              # full campaign
#   bash scripts/run_csdi_training.sh --inspect    # phase 0 only, no tmux
#   bash scripts/run_csdi_training.sh --smoke-only # phases 0-1, no full run
#   EPOCHS=30 bash scripts/run_csdi_training.sh    # override epochs

set -u

REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="csdi_train"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/csdi_${STAMP}"
EPOCHS="${EPOCHS:-60}"
BATCH="${BATCH:-32}"
SEQLEN="${SEQLEN:-72}"
STRIDE="${STRIDE:-24}"

MODE="full"
for a in "$@"; do
  case "$a" in
    --inspect)    MODE="inspect" ;;
    --smoke-only) MODE="smoke" ;;
  esac
done

# ---------------------------------------------------------------- #
# Self-wrap in tmux (skip for --inspect, which is quick + interactive)
# ---------------------------------------------------------------- #
if [ "$MODE" != "inspect" ] && [ -z "${TMUX:-}" ] && [ -z "${CSDI_WRAPPED:-}" ]; then
  echo ">>> launching in tmux session '$SESSION' (attach: tmux attach -t $SESSION)"
  exec tmux new-session -s "$SESSION" \
    "CSDI_WRAPPED=1 EPOCHS=$EPOCHS BATCH=$BATCH SEQLEN=$SEQLEN STRIDE=$STRIDE bash '$0' $*; \
     echo; echo '=== run_csdi_training.sh finished; press enter to close ==='; read"
fi

# ---------------------------------------------------------------- #
# Environment (miniforge; conda run -n FAILS on this box)
# ---------------------------------------------------------------- #
set +u
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mesonet-interp
set -u
if [ "$CONDA_DEFAULT_ENV" != "mesonet-interp" ]; then
  echo "FATAL: mesonet-interp not active (got '$CONDA_DEFAULT_ENV')"; exit 1
fi

cd "$REPO" || { echo "FATAL: no repo at $REPO"; exit 1; }
mkdir -p "$LOGDIR"

# ---------------------------------------------------------------- #
# Preflight gates
# ---------------------------------------------------------------- #
fail=0
[ -f "src/features/station_covariates.py" ] || { echo "GATE: src/features/station_covariates.py missing (copy it in first)"; fail=1; }
[ -f "scripts/train_csdi.py" ]              || { echo "GATE: scripts/train_csdi.py missing"; fail=1; }
STATION_CACHE="${STATION_CACHE:-$REPO/data/processed/stations.parquet}"
[ -f "$STATION_CACHE" ] || { echo "GATE: station cache not found at $STATION_CACHE (set STATION_CACHE=...)"; fail=1; }
CACHE_ROOT="${CACHE_ROOT:-$REPO/data/cache}"
#if ! ls "$CACHE_ROOT"/*.zarr >/dev/null 2>&1; then
#  echo "GATE: no per-source covariate Zarrs under $CACHE_ROOT (set CACHE_ROOT=...)"; fail=1
#fi
if [ ! -d "$CACHE_ROOT/hrrr/covariate_hrrr.zarr" ]; then
  echo "GATE: HRRR cube not found at $CACHE_ROOT/hrrr/covariate_hrrr.zarr (set CACHE_ROOT=...)"; fail=1
fi
if [ ! -d "$REPO/data/static/static.zarr" ]; then
  echo "GATE: static layers not found at $REPO/data/static/static.zarr"; fail=1
fi
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null \
  || { echo "GATE: torch.cuda unavailable in this env"; fail=1; }
[ "$fail" -eq 0 ] || { echo "FATAL: preflight failed"; exit 1; }

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv | tee "$LOGDIR/gpu_at_start.txt"

COMMON=( --station-cache "$STATION_CACHE" --cache-root "$CACHE_ROOT" )

echo "============================================================" | tee "$LOGDIR/campaign.log"
echo " CSDI TRAINING CAMPAIGN  $STAMP  mode=$MODE"                  | tee -a "$LOGDIR/campaign.log"
echo " epochs=$EPOCHS batch=$BATCH seq_len=$SEQLEN stride=$STRIDE"  | tee -a "$LOGDIR/campaign.log"
echo " logs -> $LOGDIR"                                             | tee -a "$LOGDIR/campaign.log"
echo "============================================================" | tee -a "$LOGDIR/campaign.log"

# ---------------------------------------------------------------- #
# Phase 0: signature inspection (always; cheap; the record of what
# the trainer actually expects lives in the log)
# ---------------------------------------------------------------- #
echo ">>> [0] --inspect" | tee -a "$LOGDIR/campaign.log"
python scripts/train_csdi.py --inspect "${COMMON[@]}" 2>&1 | tee "$LOGDIR/phase0_inspect.log"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FATAL: --inspect failed (rc=$rc) -- imports broken; see phase0 log"; exit 1; }
[ "$MODE" = "inspect" ] && { echo "inspect-only mode done."; exit 0; }

# ---------------------------------------------------------------- #
# Phase 1: smoke (3 stations, 1 month, 2 epochs) -- the gate
# ---------------------------------------------------------------- #
echo ">>> [1] SMOKE" | tee -a "$LOGDIR/campaign.log"
python scripts/train_csdi.py --smoke "${COMMON[@]}" \
  2>&1 | tee "$LOGDIR/phase1_smoke.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "FATAL: smoke failed (rc=$rc)." | tee -a "$LOGDIR/campaign.log"
  echo "  rc=2 means a ###ADAPT### site needs the one-line signature fix" | tee -a "$LOGDIR/campaign.log"
  echo "  (see $LOGDIR/phase0_inspect.log for the true signatures)."      | tee -a "$LOGDIR/campaign.log"
  exit 1
fi
echo "smoke PASSED" | tee -a "$LOGDIR/campaign.log"
[ "$MODE" = "smoke" ] && { echo "smoke-only mode done."; exit 0; }

# ---------------------------------------------------------------- #
# Phase 2+3: full training + conformal calibration
# (tensor build for 2021-2023 runs inside and is cached to .npz, so a
#  crashed/re-run campaign skips straight past it)
# ---------------------------------------------------------------- #
echo ">>> [2] FULL TRAINING ($EPOCHS epochs)" | tee -a "$LOGDIR/campaign.log"
python scripts/train_csdi.py "${COMMON[@]}" \
  --epochs "$EPOCHS" --batch "$BATCH" \
  --seq-len "$SEQLEN" --stride "$STRIDE" \
  2>&1 | tee "$LOGDIR/phase2_full.log"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FATAL: full training failed (rc=$rc); see phase2 log" | tee -a "$LOGDIR/campaign.log"; exit 1; }

echo "============================================================" | tee -a "$LOGDIR/campaign.log"
echo " CAMPAIGN COMPLETE $(date +%F\ %T)"                           | tee -a "$LOGDIR/campaign.log"
echo " checkpoint dir: $REPO/checkpoints (expect a csdi checkpoint"  | tee -a "$LOGDIR/campaign.log"
echo " + conformal.json). Next: wire the runtime fill path"          | tee -a "$LOGDIR/campaign.log"
echo " (runner.py station_id one-liner) and run fill-gaps."          | tee -a "$LOGDIR/campaign.log"
echo " If calibrate() lacked n_strata (see phase2 log WARNING),"     | tee -a "$LOGDIR/campaign.log"
echo " add the arg and re-run calibration before trusting the"       | tee -a "$LOGDIR/campaign.log"
echo " decile-CQR sentence in the manuscript."                       | tee -a "$LOGDIR/campaign.log"
echo "============================================================" | tee -a "$LOGDIR/campaign.log"
