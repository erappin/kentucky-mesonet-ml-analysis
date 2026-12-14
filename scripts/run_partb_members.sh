#!/usr/bin/env bash
# run_partb_members.sh - Part B member-run orchestrator. Run from the repo root:
#     bash scripts/run_partb_members.sh
# The script launches ITSELF inside a detached tmux session (partb_members), so
# it survives SSH disconnects with no manual tmux step. Monitor with:
#     tmux attach -t partb_members      (detach again with Ctrl-b d)
#     tail -f outputs/logs/partb_members/orchestrator.log
#
# Sequence:
#   1. SMOKE GATE: one-GPU --smoke run with --save-members, then a programmatic
#      check of the smoke parquet (NE rows per station-hour, members differ,
#      values finite, member-mean vs obs RMSE printed for comparison against the
#      POINT METRIC line in the smoke log). ABORTS if any check fails.
#   2. STRIDED MEMBER RUNS: torchrun, both GPUs, 2025, stride 24, n_steps 16,
#      n_ensemble 16 (the verdict-run cost envelope), for air_temperature and
#      station_pressure sequentially. Fully resumable at the file level: each
#      rank's parquet is an atomic full rewrite, so a re-run regenerates it.
#   3. STAGE 1 EVAL: bash scripts/run_eval_distributions.sh (re-runs the cheap
#      Stage 0 too, then fills Stage 1 from outputs/loo_members/), putting the
#      Gaussian and ensemble columns side by side under results_partb/.
set -euo pipefail

# ------------------- tmux self-launch (survives SSH disconnect) --------------
SESSION=partb_members
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists (a run may be active)." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    echo "  kill:    tmux kill-session -t $SESSION   (only if you are sure)" >&2
    exit 1
  fi
  mkdir -p outputs/logs/partb_members
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/partb_members/orchestrator.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/partb_members/orchestrator.log"
  exit 0
fi
# ------------------------- (below runs inside tmux) --------------------------

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

VARS="air_temperature station_pressure"
YEAR=2025
NE=16
STRIDE=23   # co-prime with 24: rotates through all clock hours over the year (stride 24 = same UTC hour daily, a diurnal anchor)
NSTEPS=16
CHUNK=24
SMOKE_NE=8
MEMBER_DIR=outputs/loo_members
LOG_DIR=outputs/logs/partb_members
mkdir -p "$MEMBER_DIR" "$LOG_DIR"

# --------------------------- 0. PRE-FLIGHT -----------------------------------
# Abort early with a CLEAR message instead of letting a stale run or occupied
# GPU surface as an opaque allocator/NVML assert mid-forward. Uses
# torch.cuda.mem_get_info (cudaMemGetInfo), which works even when NVML is
# broken (the recurring "Can't initialize NVML" warning on this host).
echo "=== PRE-FLIGHT: stale processes and GPU memory ==="
STALE=$(pgrep -f "predict_diffusion_loo.py" || true)
if [ -n "$STALE" ]; then
  echo "ERROR: stale predict_diffusion_loo.py process(es) still running: $STALE" >&2
  echo "  they are holding GPU memory. Kill them first:" >&2
  echo "    pkill -9 -f predict_diffusion_loo.py; pkill -9 -f torchrun" >&2
  exit 1
fi
python - <<'PY'
import sys
import torch

assert torch.cuda.is_available(), "CUDA not available"
n = torch.cuda.device_count()
bad = []
for d in range(n):
    free_b, total_b = torch.cuda.mem_get_info(d)
    free, total = free_b / 1e9, total_b / 1e9
    print(f"  GPU {d}: {free:.1f} / {total:.1f} GB free")
    if free < 0.75 * total:
        bad.append(d)
    # prove we can actually allocate on this device
    x = torch.empty(256, 1024, 1024, device=f"cuda:{d}")  # ~1 GB
    del x
    torch.cuda.empty_cache()
if bad:
    print(f"ERROR: GPU(s) {bad} have <75% memory free; something else is "
          f"holding VRAM (zombie run? another user?). Aborting.", file=sys.stderr)
    sys.exit(1)
print("  pre-flight OK: all GPUs allocatable and mostly free")
PY

# --------------------------- 1. SMOKE GATE -----------------------------------
SMOKE_VAR=air_temperature
SMOKE_TPL="$MEMBER_DIR/smoke_{var}_{year}_rank{rank}.parquet"
SMOKE_PQ="$MEMBER_DIR/smoke_${SMOKE_VAR}_${YEAR}_rank0.parquet"
SMOKE_LOG="$LOG_DIR/smoke_${SMOKE_VAR}.log"

echo "=== SMOKE GATE: $SMOKE_VAR (1 GPU, 4 hours, NE=$SMOKE_NE) ==="
rm -f "$SMOKE_PQ"
python scripts/predict_diffusion_loo.py \
    --variable "$SMOKE_VAR" --use-hrrr --year "$YEAR" \
    --n-ensemble "$SMOKE_NE" --n-steps "$NSTEPS" --chunk "$CHUNK" \
    --smoke \
    --save-members "$SMOKE_TPL" \
    2>&1 | tee "$SMOKE_LOG"

echo "=== SMOKE GATE: checking $SMOKE_PQ ==="
python - "$SMOKE_PQ" "$SMOKE_NE" <<'PY'
import sys
import numpy as np
import polars as pl

pq, ne = sys.argv[1], int(sys.argv[2])
df = pl.read_parquet(pq)
need = {"station", "valid_time", "member", "value", "obs", "idw"}
missing = need - set(df.columns)
assert not missing, f"missing columns: {missing}"

g = df.group_by(["station", "valid_time"]).agg(
    n=pl.len(),
    nuniq=pl.col("value").n_unique(),
    vmean=pl.col("value").mean(),
    obs=pl.col("obs").first(),
)
bad_n = g.filter(pl.col("n") != ne)
assert bad_n.height == 0, f"{bad_n.height} station-hours without exactly {ne} members"
bad_u = g.filter(pl.col("nuniq") < 2)
assert bad_u.height == 0, f"{bad_u.height} station-hours with identical members"
vals = df["value"].to_numpy()
assert np.all(np.isfinite(vals)), "non-finite member values"

err = g["vmean"].to_numpy() - g["obs"].to_numpy()
rmse = float(np.sqrt(np.mean(err ** 2)))
print(f"SMOKE OK: {g.height} station-hours x {ne} members, "
      f"{df['station'].n_unique()} stations")
print(f"SMOKE OK: member-mean vs obs RMSE = {rmse:.4f} "
      f"(compare against POINT METRIC RMSE in the smoke log; "
      f"should agree to float/sampling tolerance)")
print(f"SMOKE OK: value range [{vals.min():.3f}, {vals.max():.3f}]")
PY
echo "=== SMOKE GATE PASSED ==="

# ----------------------- 2. STRIDED MEMBER RUNS ------------------------------
MEMBER_TPL="$MEMBER_DIR/{var}_{year}_members_rank{rank}.parquet"
for VAR in $VARS; do
  echo "=== MEMBER RUN: $VAR $YEAR (2 GPUs, stride=$STRIDE, NE=$NE, n_steps=$NSTEPS) ==="
  torchrun --standalone --nproc_per_node=2 scripts/predict_diffusion_loo.py \
      --variable "$VAR" --use-hrrr --year "$YEAR" \
      --n-ensemble "$NE" --stride "$STRIDE" --n-steps "$NSTEPS" --chunk "$CHUNK" \
      --save-members "$MEMBER_TPL" \
      2>&1 | tee "$LOG_DIR/members_${VAR}_${YEAR}.log"
  for R in 0 1; do
    F="$MEMBER_DIR/${VAR}_${YEAR}_members_rank${R}.parquet"
    if [ ! -s "$F" ]; then
      echo "ERROR: expected member parquet missing or empty: $F" >&2
      exit 1
    fi
  done
  echo "=== MEMBER RUN DONE: $VAR ==="
done

# --------------------------- 3. STAGE 1 EVAL ---------------------------------
echo "=== EVAL: bash scripts/run_eval_distributions.sh ==="
bash scripts/run_eval_distributions.sh

echo "=== ALL DONE ==="
echo "Gaussian vs ensemble, side by side (PRIMARY, 2025-only):"
echo "  results_partb/dist_eval_gaussian_2025only/metrics_summary_<var>.csv"
echo "  results_partb/dist_eval_2025only/metrics_summary_<var>.csv"
