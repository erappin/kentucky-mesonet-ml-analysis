#!/usr/bin/env bash
# run_precip_grid.sh
# Full precip-analysis production for BOTH years, native 500m grid, 2-member
# ensemble, 5-min -> hourly. ~4 s/hour => ~10 h/year => ~20 h total. tmux, env-safe.
# Output: outputs/precip_analysis/precip_analysis_hourly_{2024,2025}.zarr
set -euo pipefail
SESSION="precip_grid"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
LOG="$ROOT/logs/precip_grid_$(date +%Y%m%d_%H%M%S).log"

# shipped 2-member precip ridge weights (ridge_stacker.py --variable precip)
W_INTERCEPT=0.035
W_GBM=0.862
W_UNET=0.420
GBM_MEDIAN="models/lightgbm/lgbm_precip_q50.txt"
UNET_CKPT="checkpoints/unet_precip_final3yr_hrrr.pt"

# STRIDE: precip is hourly. A stride-3 first pass (~every 3rd hour) gives a real
# MRMS verification number in ~1/3 the time; set STRIDE=1 for full density later.
STRIDE=3

if [[ -z "${TMUX:-}" ]]; then
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "session exists; tmux attach -t $SESSION"; exit 1; }
  mkdir -p "$ROOT/logs"
  tmux new-session -d -s "$SESSION" "bash '$0' --inside 2>&1 | tee '$LOG'"
  echo "launched. attach: tmux attach -t $SESSION   log: $LOG"
  exit 0
fi

source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"

echo "============================================================"
echo " PRECIP GRID PRODUCTION -- both years, native 500m"
echo " weights: intercept=$W_INTERCEPT gbm=$W_GBM unet=$W_UNET"
echo " started $(date)"
echo "============================================================"

for Y in 2025 2024; do   # 2025 first (test year, the headline)
  echo
  echo ">>> ===== producing $Y ====="
  echo ">>> $(date)"
  python scripts/produce_precip_grid.py --year "$Y" \
      --gbm-median "$GBM_MEDIAN" --unet-ckpt "$UNET_CKPT" \
      --w-intercept "$W_INTERCEPT" --w-gbm "$W_GBM" --w-unet "$W_UNET" \
      --stride-hours "$STRIDE"
done

echo
echo "============================================================"
echo " DONE $(date)"
echo " outputs/precip_analysis/precip_analysis_hourly_{2024,2025}.zarr"
echo " Next: transfer MRMS to server, then verify_mrms.py (block-mean the"
echo " native 500m analysis to MRMS 1km, gridded RMSE/bias + POD/FAR/CSI)."
echo "============================================================"
