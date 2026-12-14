#!/usr/bin/env bash
# run_precip_grid_seamless.sh
# ===========================
# Precip analysis production with the TILE-SEAM FIX, matching how the other
# seven variables were regenerated (Hann feather blend, --overlap 96, stride 1).
#
# Prerequisite: scripts/produce_precip_grid.py must be patched first --
#   python patch_precip_seams.py
#   grep -c '_tile_taper' scripts/produce_precip_grid.py     # want >= 2
#   grep -c '"--overlap"' scripts/produce_precip_grid.py     # want 1
# Unpatched, the producer hard-stitches non-overlapping tiles and leaves seams.
#
# Output: outputs/precip_analysis/precip_analysis_hourly_{2024,2025}.zarr
#   (this filename is what manuscript_figures.py expects for precip)
#
# Timing: the seam fix uses overlapping tiles, so there are ~2.1x more tiles per
# hour (60 vs 28 at tile=256/overlap=96 on the 1007x1586 grid). At the recorded
# ~4 s/hour that becomes ~8-9 s/hour => ~20-22 h per year. PARALLEL=1 runs the
# two years concurrently on the two A6000s, so both finish in ~one year's time.
#
# Usage:
#   bash scripts/run_precip_grid_seamless.sh                  # both years, 2 GPUs
#   PARALLEL=0 bash scripts/run_precip_grid_seamless.sh       # sequential, 1 GPU
#   YEARS='2025' bash scripts/run_precip_grid_seamless.sh     # test year only
#   STRIDE=3 bash scripts/run_precip_grid_seamless.sh         # quick 1/3-density pass
#   LIMIT=24 YEARS='2025' bash scripts/run_precip_grid_seamless.sh   # smoke test
#
# Attach: tmux attach -t precip_seamless
#
# WARNING: --limit writes ONLY N hours with mode="w" and CLOBBERS the full zarr.
# Use LIMIT only for a smoke test you intend to overwrite afterwards.

set -uo pipefail

SESSION="precip_seamless"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

# shipped 2-member precip ridge weights (ridge_stacker.py --variable precip)
W_INTERCEPT="${W_INTERCEPT:-0.035}"
W_GBM="${W_GBM:-0.862}"
W_UNET="${W_UNET:-0.420}"
GBM_MEDIAN="${GBM_MEDIAN:-models/lightgbm/lgbm_precip_q50.txt}"
UNET_CKPT="${UNET_CKPT:-checkpoints/unet_precip_final3yr_hrrr.pt}"

OVERLAP="${OVERLAP:-96}"      # matches the seven other variables
STRIDE="${STRIDE:-1}"         # every hour, matching the other variables
TILE="${TILE:-256}"
LIMIT="${LIMIT:-0}"
YEARS="${YEARS:-2025 2024}"   # test year first
PARALLEL="${PARALLEL:-1}"     # 1 = one year per GPU, concurrently

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/precip_seamless_$TS}"

if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching precip production in tmux '$SESSION'"
  echo "  years='$YEARS'  overlap=$OVERLAP  stride=$STRIDE  parallel=$PARALLEL"
  echo "  ckpt=$UNET_CKPT"
  echo "  logs -> $LOGDIR   attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "W_INTERCEPT='$W_INTERCEPT' W_GBM='$W_GBM' W_UNET='$W_UNET' \
     GBM_MEDIAN='$GBM_MEDIAN' UNET_CKPT='$UNET_CKPT' OVERLAP='$OVERLAP' \
     STRIDE='$STRIDE' TILE='$TILE' LIMIT='$LIMIT' YEARS='$YEARS' \
     PARALLEL='$PARALLEL' LOGDIR='$LOGDIR' bash '$0' --inside 2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"
stamp(){ date '+%Y-%m-%d %H:%M:%S'; }

echo "============================================================"
echo " PRECIP GRID PRODUCTION (seam-fixed)  started $(stamp)"
echo " weights: intercept=$W_INTERCEPT gbm=$W_GBM unet=$W_UNET"
echo " overlap=$OVERLAP  stride=$STRIDE  tile=$TILE  years='$YEARS'"
echo "============================================================"

# ---- refuse to run unpatched: that would produce seamed fields ----
if ! grep -q '"--overlap"' scripts/produce_precip_grid.py; then
  echo
  echo "!! scripts/produce_precip_grid.py has no --overlap flag."
  echo "!! It is UNPATCHED and would hard-stitch tiles, leaving seams."
  echo "!! Run:  python patch_precip_seams.py"
  echo "!! Aborting."
  exit 2
fi
echo "seam fix present in produce_precip_grid.py (--overlap found)"

LIMIT_ARG=""
[[ "$LIMIT" != "0" ]] && LIMIT_ARG="--limit $LIMIT" && \
  echo "!! LIMIT=$LIMIT set: the zarr will contain ONLY $LIMIT hours (mode=w clobbers)"

run_year(){   # year, gpu
  local Y="$1" GPU="$2"
  local log="$LOGDIR/precip_${Y}.log"
  echo "  [$(stamp)] producing $Y on GPU $GPU  ($log)"
  CUDA_VISIBLE_DEVICES="$GPU" python scripts/produce_precip_grid.py --year "$Y" \
      --gbm-median "$GBM_MEDIAN" --unet-ckpt "$UNET_CKPT" \
      --w-intercept "$W_INTERCEPT" --w-gbm "$W_GBM" --w-unet "$W_UNET" \
      --tile "$TILE" --overlap "$OVERLAP" --stride-hours "$STRIDE" $LIMIT_ARG \
      > "$log" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then echo "  [$(stamp)] ok   precip $Y"
  else echo "  [$(stamp)] FAIL precip $Y (rc=$rc)  see $log"; fi
  return $rc
}

fail=0
if [[ "$PARALLEL" == "1" ]]; then
  gpu=0; pids=(); names=()
  for Y in $YEARS; do
    run_year "$Y" "$gpu" & pids+=($!); names+=("$Y")
    gpu=$(( (gpu + 1) % 2 ))
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { fail=$((fail+1)); echo "  year ${names[$i]} failed"; }
  done
else
  for Y in $YEARS; do run_year "$Y" 0 || fail=$((fail+1)); done
fi

echo
echo "============================================================"
echo " DONE $(stamp)  ($fail failures)"
echo " outputs/precip_analysis/precip_analysis_hourly_*.zarr"
echo
echo " Next:"
echo "   1. verify hours:  python -c \"import xarray as xr; d=xr.open_zarr('outputs/precip_analysis/precip_analysis_hourly_2025.zarr'); print(d.time.size,'hours')\""
echo "   2. precip aggregate (5 obs methods; HRRR correctly skipped -- no HRRR precip field):"
echo "      YEARS='2024 2025' VARS='precip' MAXPROC=1 bash scripts/run_crossyear_aggregates.sh"
echo "      (BACK UP aggregate_summary_*.csv first -- year mode opens it with mode=w)"
echo "============================================================"
