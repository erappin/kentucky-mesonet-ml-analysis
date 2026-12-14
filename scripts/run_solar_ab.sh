#!/usr/bin/env bash
# run_solar_ab.sh - Part B 5d: the with/without-satellite A/B for the solar
# analysis member. Run from the repo root AFTER the proxy validation gate has
# PASSED and the FULL-window proxy build has completed:
#     bash scripts/run_solar_ab.sh
# Self-launches into detached tmux session 'solar_ab'. Monitor with EITHER:
#     tmux attach -t solar_ab
#     tail -f outputs/logs/solar_ab/ab.log
#
# Design (PARTB_5D_INGEST_DESIGN.md section 5): both arms train the Part A
# U-Net swdn member from the production configuration with IDENTICAL
# 26-channel architecture; the baseline arm zeroes the GOES channels
# (--mask-goes, the mask_hrrr precedent), the satellite arm uses them. The
# Part A checkpoints are untouched: both arms carry versioned tags.
#     A (baseline):  checkpoints/unet_solar_radiation_goesbase.pt
#     B (satellite): checkpoints/unet_solar_radiation_goes.pt
set -euo pipefail

SESSION=solar_ab
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    exit 1
  fi
  mkdir -p outputs/logs/solar_ab
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/solar_ab/ab.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/solar_ab/ab.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

VAR=solar_radiation
EPOCHS=60
LOG_DIR=outputs/logs/solar_ab
mkdir -p "$LOG_DIR"

# --------------------------- PRE-FLIGHT --------------------------------------
echo "=== PRE-FLIGHT ==="
STALE=$(pgrep -f "train_unet_ddp.py|predict_diffusion_loo.py|train_flow" || true)
[ -z "$STALE" ] || { echo "ERROR: stale process(es): $STALE" >&2; exit 1; }
grep -q "use_goes" scripts/train_unet_ddp.py \
  || { echo "ERROR: trainer not patched; run scripts/patch_train_unet_goes.py" >&2; exit 1; }
grep -q "use_goes" src/data/tile_dataset.py \
  || { echo "ERROR: TileDataset not patched" >&2; exit 1; }
python - <<'PY'
import sys
import numpy as np
import zarr
root = zarr.open("data/cache/covariate_goes.zarr", mode="r")
assert "swdn_proxy" in root, "swdn_proxy missing: run the FULL-window proxy build first"
t = np.asarray(root["time"])
# proxy coverage check on the training+eval span: sample validity fractions
idx = np.linspace(0, len(t) - 1, 60).astype(int)
fr = float(np.mean([np.asarray(root["swdn_proxy_valid"][i]).mean() for i in idx]))
print(f"  proxy present, {len(t)} hours, sampled validity fraction {fr:.3f}")
assert fr > 0.5, "proxy validity suspiciously low; check the proxy build"
PY
python - <<'PY'
import sys, torch
assert torch.cuda.is_available()
for d in range(torch.cuda.device_count()):
    free_b, total_b = torch.cuda.mem_get_info(d)
    print(f"  GPU {d}: {free_b/1e9:.1f} / {total_b/1e9:.1f} GB free")
    assert free_b > 0.75 * total_b, f"GPU {d} busy"
print("  pre-flight OK")
PY

# IMPORTANT: GOES covers 2024-2025 only, so BOTH arms train on 2024 (the
# window with satellite data and outside the 2025 evaluation year) rather
# than the Part A 2021-2023 window. This is a controlled comparison between
# arms, NOT a reproduction of the Part A configuration; the manuscript states
# both facts. Val on the first quarter of 2025; LOO eval on all of 2025.
TRAIN_ARGS="--variable $VAR --use-hrrr --use-goes --epochs $EPOCHS \
  --per-gpu-batch 4 \
  --train-start 2024-01-01T00 --train-end 2025-01-01T00 \
  --val-start 2025-01-01T00 --val-end 2025-04-01T00"

# --------------------------- SMOKE (satellite arm, 1 GPU) --------------------
echo "=== SMOKE: satellite arm, 26-channel path, ~200 steps ==="
python scripts/train_unet_ddp.py $TRAIN_ARGS --tag goessmoke \
    --epochs 1 --samples-per-epoch 6400 \
    2>&1 | tee "$LOG_DIR/smoke.log"
grep -q "26" "$LOG_DIR/smoke.log" \
  || echo "WARNING: could not confirm 26 channels in the smoke log; inspect."
rm -f checkpoints/unet_${VAR}_goessmoke.pt

# --------------------------- ARM A: baseline (masked GOES) -------------------
echo "=== ARM A (baseline, mask-goes): $VAR ==="
torchrun --standalone --nproc_per_node=2 scripts/train_unet_ddp.py \
    $TRAIN_ARGS --mask-goes --tag goesbase \
    2>&1 | tee "$LOG_DIR/train_A_base.log"
[ -s "checkpoints/unet_${VAR}_goesbase.pt" ] \
  || { echo "ERROR: arm A checkpoint missing" >&2; exit 1; }

# --------------------------- ARM B: satellite --------------------------------
echo "=== ARM B (satellite): $VAR ==="
torchrun --standalone --nproc_per_node=2 scripts/train_unet_ddp.py \
    $TRAIN_ARGS --tag goes \
    2>&1 | tee "$LOG_DIR/train_B_goes.log"
[ -s "checkpoints/unet_${VAR}_goes.pt" ] \
  || { echo "ERROR: arm B checkpoint missing" >&2; exit 1; }

echo "=== TRAINING DONE: both arms ==="
echo "  A: checkpoints/unet_${VAR}_goesbase.pt"
echo "  B: checkpoints/unet_${VAR}_goes.pt"
echo "next: the LOO evaluation runner (both arms, 2025, identical protocol)"
echo "  -> upload the Part A U-Net LOO eval script if not yet provided"
