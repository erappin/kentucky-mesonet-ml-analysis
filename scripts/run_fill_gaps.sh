#!/usr/bin/env bash
# run_fill_gaps.sh -- gap-filling campaign launcher (house style).
#
# Phases:
#   P. apply patch_fill_path.py (idempotent) + compile check
#   0. fill_gaps_csdi.py --inspect   (runner fields on record, no tmux)
#   1. fill_gaps_csdi.py --smoke     (3 stations, Jan-Feb 2021)  [gate]
#   2. full fill of the QC'd cache -> stations_gapfilled.parquet
#
# Usage:
#   bash scripts/run_fill_gaps.sh              # full campaign
#   bash scripts/run_fill_gaps.sh --inspect    # phases P+0 only
#   bash scripts/run_fill_gaps.sh --smoke-only # phases P-1

set -u

REPO="${REPO:-$HOME/mesonet_interpolation}"
SESSION="csdi_fill"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO/logs/fill_${STAMP}"

MODE="full"
for a in "$@"; do
  case "$a" in
    --inspect)    MODE="inspect" ;;
    --smoke-only) MODE="smoke" ;;
  esac
done

if [ "$MODE" != "inspect" ] && [ -z "${TMUX:-}" ] && [ -z "${FILL_WRAPPED:-}" ]; then
  echo ">>> launching in tmux session '$SESSION' (attach: tmux attach -t $SESSION)"
  exec tmux new-session -s "$SESSION" \
    "FILL_WRAPPED=1 bash '$0' $*; \
     echo; echo '=== run_fill_gaps.sh finished; press enter to close ==='; read"
fi

set +u
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mesonet-interp
set -u
[ "$CONDA_DEFAULT_ENV" = "mesonet-interp" ] \
  || { echo "FATAL: mesonet-interp not active"; exit 1; }

cd "$REPO" || { echo "FATAL: no repo at $REPO"; exit 1; }
mkdir -p "$LOGDIR"

# ---------------------------------------------------------------- #
# Preflight gates
# ---------------------------------------------------------------- #
fail=0
[ -f "scripts/patch_fill_path.py" ]  || { echo "GATE: scripts/patch_fill_path.py missing"; fail=1; }
[ -f "scripts/fill_gaps_csdi.py" ]   || { echo "GATE: scripts/fill_gaps_csdi.py missing"; fail=1; }
[ -f "data/cache/stations.parquet" ] || { echo "GATE: station cache missing"; fail=1; }
[ -d "data/cache/hrrr/covariate_hrrr.zarr" ] || { echo "GATE: HRRR cube missing"; fail=1; }
[ -d "data/static/static.zarr" ]     || { echo "GATE: static.zarr missing"; fail=1; }
CKPT="${CKPT:-checkpoints/csdi_86stn_3yr_s72_e60.pt}"
[ -f "$CKPT" ] || { echo "GATE: checkpoint not found at $CKPT (set CKPT=...)"; fail=1; }
[ -f "checkpoints/conformal.json" ]  || { echo "GATE: conformal.json missing"; fail=1; }
[ -f "data/processed/csdi_tensors/csdi_norm_stats.npz" ] \
  || { echo "GATE: csdi_norm_stats.npz missing (produced by training)"; fail=1; }
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null \
  || { echo "GATE: CUDA unavailable"; fail=1; }
[ "$fail" -eq 0 ] || { echo "FATAL: preflight failed"; exit 1; }

echo "============================================================" | tee "$LOGDIR/campaign.log"
echo " GAP-FILL CAMPAIGN  $STAMP  mode=$MODE  ckpt=$CKPT"           | tee -a "$LOGDIR/campaign.log"
echo " logs -> $LOGDIR"                                             | tee -a "$LOGDIR/campaign.log"
echo "============================================================" | tee -a "$LOGDIR/campaign.log"

# ---------------------------------------------------------------- #
# Phase P: apply the fill-path patch (idempotent)
# ---------------------------------------------------------------- #
echo ">>> [P] patch_fill_path" | tee -a "$LOGDIR/campaign.log"
python scripts/patch_fill_path.py 2>&1 | tee "$LOGDIR/phaseP_patch.log"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FATAL: patch failed (rc=$rc)"; exit 1; }
grep -q 'covariate_lookup(row\["station_id"\]' src/imputation/runner.py \
  || { echo "FATAL: patch marker absent from runner.py after patching"; exit 1; }

# ---------------------------------------------------------------- #
# Phase 0: inspect (runner fields + fill signature on record)
# ---------------------------------------------------------------- #
echo ">>> [0] --inspect" | tee -a "$LOGDIR/campaign.log"
python scripts/fill_gaps_csdi.py --inspect --ckpt "$CKPT" \
  2>&1 | tee "$LOGDIR/phase0_inspect.log"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FATAL: inspect failed (rc=$rc)"; exit 1; }
[ "$MODE" = "inspect" ] && { echo "inspect-only done."; exit 0; }

# ---------------------------------------------------------------- #
# Phase 1: smoke (3 stations, Jan-Feb 2021)  -- the gate
# ---------------------------------------------------------------- #
echo ">>> [1] SMOKE" | tee -a "$LOGDIR/campaign.log"
python scripts/fill_gaps_csdi.py --smoke --ckpt "$CKPT" \
  2>&1 | tee "$LOGDIR/phase1_smoke.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "FATAL: smoke failed (rc=$rc)." | tee -a "$LOGDIR/campaign.log"
  echo "  rc=2: a runner field needs mapping -- see phase0 log for the"  | tee -a "$LOGDIR/campaign.log"
  echo "  field list and add it to cand in scripts/fill_gaps_csdi.py."   | tee -a "$LOGDIR/campaign.log"
  exit 1
fi
echo "smoke PASSED" | tee -a "$LOGDIR/campaign.log"
[ "$MODE" = "smoke" ] && { echo "smoke-only done."; exit 0; }

# ---------------------------------------------------------------- #
# Phase 2: full fill
# ---------------------------------------------------------------- #
echo ">>> [2] FULL FILL" | tee -a "$LOGDIR/campaign.log"
python scripts/fill_gaps_csdi.py --ckpt "$CKPT" \
  2>&1 | tee "$LOGDIR/phase2_full.log"
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || { echo "FATAL: full fill failed (rc=$rc)" | tee -a "$LOGDIR/campaign.log"; exit 1; }

echo "============================================================" | tee -a "$LOGDIR/campaign.log"
echo " FILL COMPLETE $(date +%F\ %T)"                               | tee -a "$LOGDIR/campaign.log"
echo " output: data/processed/stations_gapfilled.parquet"            | tee -a "$LOGDIR/campaign.log"
echo " Check the per-imp_flag summary at the end of phase2_full.log" | tee -a "$LOGDIR/campaign.log"
echo " (flag counts + finite fractions per gap type A/B/C/D)."       | tee -a "$LOGDIR/campaign.log"
echo "============================================================" | tee -a "$LOGDIR/campaign.log"
