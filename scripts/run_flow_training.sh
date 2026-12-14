#!/usr/bin/env bash
# run_flow_training.sh - Part B deliverable (ii): train the flow-matching member
# for both distributional variables. Run from the repo root:
#     bash scripts/run_flow_training.sh
# Self-launches into detached tmux session 'flow_training'. Monitor with EITHER:
#     tmux attach -t flow_training
#     tail -f outputs/logs/flow/training.log
#
# Sequence: pre-flight (stale procs, GPU memory) -> one-GPU smoke gate
# (loss finite + trending down, same gate as the diffusion trainer) -> full
# torchrun training for air_temperature then station_pressure. Checkpoints land
# in checkpoints/flow_{var}_final3yr.pt. Hyperparameters mirror the diffusion
# member exactly so the 5b comparison isolates the sampler.
set -euo pipefail

SESSION=flow_training
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    exit 1
  fi
  mkdir -p outputs/logs/flow
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/flow/training.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/flow/training.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

VARS="air_temperature station_pressure"
LOG_DIR=outputs/logs/flow
mkdir -p "$LOG_DIR"

# --------------------------- PRE-FLIGHT --------------------------------------
echo "=== PRE-FLIGHT: stale processes and GPU memory ==="
STALE=$(pgrep -f "train_flow_matching_ddp.py|predict_diffusion_loo.py" || true)
if [ -n "$STALE" ]; then
  echo "ERROR: stale training/predict process(es): $STALE" >&2
  echo "  pkill -9 -f train_flow_matching_ddp.py; pkill -9 -f predict_diffusion_loo.py" >&2
  exit 1
fi
python - <<'PY'
import sys, torch
assert torch.cuda.is_available(), "CUDA not available"
bad = []
for d in range(torch.cuda.device_count()):
    free_b, total_b = torch.cuda.mem_get_info(d)
    print(f"  GPU {d}: {free_b/1e9:.1f} / {total_b/1e9:.1f} GB free")
    if free_b < 0.75 * total_b:
        bad.append(d)
    x = torch.empty(256, 1024, 1024, device=f"cuda:{d}"); del x
    torch.cuda.empty_cache()
if bad:
    print(f"ERROR: GPU(s) {bad} <75% free; something is holding VRAM.", file=sys.stderr)
    sys.exit(1)
print("  pre-flight OK")
PY

# --------------------------- SMOKE GATE --------------------------------------
# ~200 optimizer steps (6400 samples / batch 4 / grad-accum 8), ~8-10 min on one
# GPU. The short 256-sample smoke gives only 8 steps at near-zero warmup LR,
# which cannot show a trend; the verdict inside the trainer is also CFM-aware
# (baseline-normalized loss, since the CFM loss floor sits near the
# zero-velocity baseline and large absolute decreases are not expected).
echo "=== SMOKE GATE: flow-matching trainer (1 GPU, ~200 steps) ==="
python scripts/train_flow_matching_ddp.py --variable air_temperature --use-hrrr \
    --epochs 1 --samples-per-epoch 6400 --smoke \
    2>&1 | tee "$LOG_DIR/smoke_train.log"
if ! grep -q "SMOKE PASS" "$LOG_DIR/smoke_train.log"; then
  echo "ERROR: flow trainer smoke did not PASS; inspect $LOG_DIR/smoke_train.log" >&2
  exit 1
fi
echo "=== SMOKE GATE PASSED ==="

# --------------------------- FULL TRAINING -----------------------------------
for VAR in $VARS; do
  echo "=== TRAIN flow member: $VAR (2 GPUs) ==="
  torchrun --standalone --nproc_per_node=2 scripts/train_flow_matching_ddp.py \
      --variable "$VAR" --use-hrrr --epochs 60 --per-gpu-batch 4 \
      2>&1 | tee "$LOG_DIR/train_${VAR}.log"
  if [ ! -s "checkpoints/flow_${VAR}_final3yr.pt" ]; then
    echo "ERROR: expected checkpoint missing: checkpoints/flow_${VAR}_final3yr.pt" >&2
    exit 1
  fi
  echo "=== TRAIN DONE: $VAR ==="
done

echo "=== ALL TRAINING DONE ==="
echo "next: bash scripts/run_flow_members.sh   (NFE-sweep member runs + eval)"
