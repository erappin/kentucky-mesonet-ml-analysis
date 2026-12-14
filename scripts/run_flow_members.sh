#!/usr/bin/env bash
# run_flow_members.sh - Part B deliverable (ii): NFE-sweep member runs for the
# flow-matching member, then the distributional evaluation that fills Table 3
# and Fig. 6 (the calibration-vs-cost frontier). Run from the repo root AFTER
# run_flow_training.sh:
#     bash scripts/run_flow_members.sh
# Self-launches into detached tmux session 'flow_members'. Monitor with EITHER:
#     tmux attach -t flow_members
#     tail -f outputs/logs/flow/members.log
#
# Sweep: Euler at n_ode_steps {2, 4, 8, 16} plus Heun-16 as the quality
# ceiling, both variables, stride 23, NE=16, no collectives, resume-safe.
# Rough wall estimate from the diffusion runs (~9.4 s per NFE per analysis-hour
# per rank): Euler 2/4/8/16 + Heun16(31 NFE) ~ 61 NFE-equivalents ~ 30 h per
# variable per rank. Trim SWEEP below if that is too long for a first pass.
set -euo pipefail

SESSION=flow_members
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    exit 1
  fi
  mkdir -p outputs/logs/flow
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/flow/members.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/flow/members.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

VARS="air_temperature station_pressure"
YEAR=2025
NE=16
STRIDE=23
CHUNK=24
SWEEP="euler:2 euler:4 euler:8 euler:16 heun:16"
MEMBER_DIR=outputs/loo_members
LOG_DIR=outputs/logs/flow
CALIB_END="2025-05-01T00:00:00"
OUT_EVAL=results_partb/dist_eval_flow_2025only
mkdir -p "$MEMBER_DIR" "$LOG_DIR" "$OUT_EVAL"

# --------------------------- PRE-FLIGHT --------------------------------------
echo "=== PRE-FLIGHT ==="
STALE=$(pgrep -f "predict_diffusion_loo.py|train_flow_matching_ddp.py" || true)
if [ -n "$STALE" ]; then
  echo "ERROR: stale process(es): $STALE" >&2
  exit 1
fi
for VAR in $VARS; do
  if [ ! -s "checkpoints/flow_${VAR}_final3yr.pt" ]; then
    echo "ERROR: missing checkpoints/flow_${VAR}_final3yr.pt (run run_flow_training.sh)" >&2
    exit 1
  fi
done
python - <<'PY'
import sys, torch
assert torch.cuda.is_available()
bad = []
for d in range(torch.cuda.device_count()):
    free_b, total_b = torch.cuda.mem_get_info(d)
    print(f"  GPU {d}: {free_b/1e9:.1f} / {total_b/1e9:.1f} GB free")
    if free_b < 0.75 * total_b:
        bad.append(d)
if bad:
    print(f"ERROR: GPU(s) {bad} <75% free.", file=sys.stderr); sys.exit(1)
print("  pre-flight OK")
PY

# --------------------------- SMOKE GATE --------------------------------------
# One cheap configuration (Euler-4), one GPU, --smoke; checks the member parquet
# with the same gate as run_partb_members.sh.
SMOKE_VAR=air_temperature
SMOKE_PQ="$MEMBER_DIR/smoke_flow_${SMOKE_VAR}_${YEAR}_rank0.parquet"
rm -f "$SMOKE_PQ"
echo "=== SMOKE GATE: flow sampler ($SMOKE_VAR, Euler-4, 1 GPU, 4 hours) ==="
python scripts/predict_diffusion_loo.py \
    --variable "$SMOKE_VAR" --use-hrrr --year "$YEAR" \
    --sampler flow --ode-solver euler --n-steps 4 \
    --n-ensemble 8 --chunk "$CHUNK" --smoke \
    --save-members "$MEMBER_DIR/smoke_flow_{var}_{year}_rank{rank}.parquet" \
    2>&1 | tee "$LOG_DIR/smoke_members.log"
python - "$SMOKE_PQ" 8 <<'PY'
import sys
import numpy as np
import polars as pl
pq, ne = sys.argv[1], int(sys.argv[2])
df = pl.read_parquet(pq)
g = df.group_by(["station", "valid_time"]).agg(n=pl.len(),
                                               nuniq=pl.col("value").n_unique(),
                                               vmean=pl.col("value").mean(),
                                               obs=pl.col("obs").first())
assert (g["n"] != ne).sum() == 0, "member count mismatch"
assert (g["nuniq"] < 2).sum() == 0, "identical members"
vals = df["value"].to_numpy()
assert np.all(np.isfinite(vals)), "non-finite member values"
err = g["vmean"].to_numpy() - g["obs"].to_numpy()
print(f"SMOKE OK: {g.height} station-hours x {ne} members | "
      f"member-mean vs obs RMSE {float(np.sqrt(np.mean(err**2))):.4f} | "
      f"value range [{vals.min():.3f}, {vals.max():.3f}]")
PY
echo "=== SMOKE GATE PASSED ==="

# --------------------------- SWEEP RUNS --------------------------------------
for VAR in $VARS; do
  for CFG in $SWEEP; do
    SOLVER="${CFG%%:*}"; NS="${CFG##*:}"
    TAG="${SOLVER}${NS}"
    TPL="$MEMBER_DIR/flow_${TAG}_{var}_{year}_members_rank{rank}.parquet"
    echo "=== FLOW MEMBER RUN: $VAR $YEAR ($SOLVER, n_ode_steps=$NS, NE=$NE, stride=$STRIDE) ==="
    torchrun --standalone --nproc_per_node=2 scripts/predict_diffusion_loo.py \
        --variable "$VAR" --use-hrrr --year "$YEAR" \
        --sampler flow --ode-solver "$SOLVER" --n-steps "$NS" \
        --n-ensemble "$NE" --stride "$STRIDE" --chunk "$CHUNK" \
        --save-members "$TPL" \
        2>&1 | tee "$LOG_DIR/members_${VAR}_${TAG}.log"
    for R in 0 1; do
      F="$MEMBER_DIR/flow_${TAG}_${VAR}_${YEAR}_members_rank${R}.parquet"
      [ -s "$F" ] || { echo "ERROR: missing $F" >&2; exit 1; }
    done
  done
done

# --------------------------- EVALUATION --------------------------------------
for VAR in $VARS; do
  for CFG in $SWEEP; do
    SOLVER="${CFG%%:*}"; NS="${CFG##*:}"
    TAG="${SOLVER}${NS}"
    echo "=== EVAL: $VAR flow $TAG ==="
    python scripts/eval_distributions.py \
        --parquet "$MEMBER_DIR/flow_${TAG}_${VAR}_${YEAR}_members_rank*.parquet" \
        --variable "${VAR}_flow_${TAG}" \
        --outdir "$OUT_EVAL" \
        --levels 50,80,90,95 \
        --calib-end "$CALIB_END" \
        --figures \
        2>&1 | tee "$OUT_EVAL/eval_${VAR}_${TAG}.log"
  done
done

echo "=== ALL DONE ==="
echo "Table 3 / Fig. 6 inputs: $OUT_EVAL/metrics_summary_*.csv"
echo "  (diffusion reference rows: results_partb/dist_eval_2025only/)"
echo "  s/analysis-hour per configuration: grep 'progress\\[rank' $LOG_DIR/members_*.log"
