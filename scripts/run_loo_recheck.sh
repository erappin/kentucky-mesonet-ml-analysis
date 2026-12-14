#!/usr/bin/env bash
# run_loo_recheck.sh -- Table 2 consistency: rerun the wind LOO
# evaluations (base + hrrr U-Nets, 2024) on the corrected cache.
#
# June parity: same script, same frozen checkpoints, full-year 2024,
# base and hrrr CONCURRENT on separate GPUs (June ran them that way at
# ~8 h per run). Two rounds (wind_u, then wind_v) ~= 16 h total.
# Reports get --report-tag *_precipfix so June JSONs are untouched.
#
# Usage:  bash scripts/run_loo_recheck.sh

set -u
REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="loo_recheck"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/loo_recheck_${STAMP}"

if [ -z "${TMUX:-}" ] && [ -z "${LOO_WRAPPED:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "FATAL: tmux session $SESSION already exists"; exit 1
  fi
  exec tmux new-session -s "$SESSION" \
    "LOO_WRAPPED=1 bash '$0' $*; echo; echo '=== loo recheck done; enter to close ==='; read"
fi

set +u; source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate mesonet-interp; set -u
[ "$CONDA_DEFAULT_ENV" = "mesonet-interp" ] || { echo FATAL env; exit 1; }
cd "$REPO" || exit 1
mkdir -p "$LOGDIR"
log(){ echo "$@" | tee -a "$LOGDIR/campaign.log"; }
log "LOO RECHECK $STAMP  (wind_u, wind_v x base, hrrr; 2024; corrected cache)"

# ---- preflight gates ------------------------------------------------
python - <<'EOF' || exit 1
import os, sys, datetime as dt
p = "data/cache/stations.parquet"
m = dt.datetime.fromtimestamp(os.path.getmtime(p))
assert m >= dt.datetime(2026, 8, 3), f"cache mtime {m} predates precipfix"
print(f"cache OK (mtime {m})")
EOF
for ck in unet_wind_u_final3yr_base.pt unet_wind_u_final3yr_hrrr.pt \
          unet_wind_v_final3yr_base.pt unet_wind_v_final3yr_hrrr.pt; do
  [ -f "checkpoints/$ck" ] || { log "FATAL: checkpoints/$ck missing"; exit 1; }
done
python -c "import torch; assert torch.cuda.device_count() >= 2" \
  || { log "FATAL: need 2 GPUs"; exit 1; }

# ---- two rounds, base+hrrr concurrent on separate GPUs --------------
for VAR in wind_u wind_v; do
  log ">>> round $VAR  ($(date +%H:%M)) -- base on GPU0, hrrr on GPU1"
  CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_leave_station_out.py \
    --variable "$VAR" --start 2024-01-01 --end 2025-01-01 \
    --checkpoint "checkpoints/unet_${VAR}_final3yr_base.pt" \
    --report-tag base_precipfix --dump-predictions \
    > "$LOGDIR/${VAR}_base.log" 2>&1 &
  P1=$!
  CUDA_VISIBLE_DEVICES=1 python scripts/evaluate_leave_station_out.py \
    --variable "$VAR" --start 2024-01-01 --end 2025-01-01 \
    --checkpoint "checkpoints/unet_${VAR}_final3yr_hrrr.pt" \
    --report-tag hrrr_precipfix --dump-predictions \
    > "$LOGDIR/${VAR}_hrrr.log" 2>&1 &
  P2=$!
  wait $P1; R1=$?
  wait $P2; R2=$?
  [ "$R1" -eq 0 ] && [ "$R2" -eq 0 ] \
    || { log "FATAL: $VAR round failed (base=$R1 hrrr=$R2); see logs"; exit 1; }
  log "    $VAR round complete ($(date +%H:%M))"
done

# ---- verdict --------------------------------------------------------
log ">>> comparator"
python scripts/compare_loo_bf.py 2>&1 | tee "$LOGDIR/verdict.txt"
log "verdict -> $LOGDIR/verdict.txt (paste it back)"
