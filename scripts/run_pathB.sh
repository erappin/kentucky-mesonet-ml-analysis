#!/usr/bin/env bash
# Path B: train baseline (13ch) + HRRR (23ch) on 2023, evaluate both on full 2024.
# Runs the whole sequence inside a detached tmux session so it survives SSH drops.
#
# Usage:
#   bash scripts/run_pathB.sh            # launches the tmux session and detaches
#   tmux attach -t pathB                 # watch progress
#   (Ctrl-b then d to detach again)
#
# Logs: logs/pathB_*.log  (one per step, tail any of them live)

set -euo pipefail

SESSION="pathB"
ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"
HRRR_ZARR="$ROOT/data/cache/hrrr/covariate_hrrr.zarr"

# --- training/eval windows ---
TRAIN_START="2023-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2024-02-01T00"   # 1-month val for ckpt selection
EVAL_START="2024-01-01";     EVAL_END="2025-01-01"     # full-year LOO (the comparison)

COMMON_TRAIN="--variable air_temperature --workers 8 --epochs 80 \
  --per-gpu-batch 8 --samples-per-epoch 4000 \
  --train-start $TRAIN_START --train-end $TRAIN_END \
  --val-start $VAL_START --val-end $VAL_END"

mkdir -p "$ROOT/logs"

# refuse to run inside an existing session of the same name
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION"
  echo "Or kill it first: tmux kill-session -t $SESSION"
  exit 1
fi

# --- preflight: confirm HRRR covers the training year before committing hours ---
echo "Preflight: checking HRRR coverage spans $TRAIN_START .. $TRAIN_END ..."
$PY - "$HRRR_ZARR" "$TRAIN_START" "$TRAIN_END" <<'PYEOF'
import sys, numpy as np, zarr
path, ts, te = sys.argv[1], np.datetime64(sys.argv[2]), np.datetime64(sys.argv[3])
g = zarr.open(path, mode="r")
t = g["time"]
raw = np.asarray(t[:])
if np.issubdtype(raw.dtype, np.datetime64):
    tt = raw.astype("datetime64[ns]")
else:
    units = dict(t.attrs).get("units", "")
    word, _, since = units.partition(" since ")
    epoch = np.datetime64(since.strip().split(".")[0].split("+")[0].replace("T", " "))
    u = {"days":"D","hours":"h","minutes":"m","seconds":"s"}.get(word.strip(), "h")
    tt = (epoch + raw.astype(f"timedelta64[{u}]")).astype("datetime64[ns]")
tt = tt.astype("datetime64[ns]")
in_train = ((tt >= ts) & (tt < te)).sum()
hours_expected = int((te - ts) / np.timedelta64(1, "h"))
cov = 100.0 * in_train / hours_expected
print(f"  HRRR hours in training window: {in_train}/{hours_expected} ({cov:.1f}%)")
if cov < 90:
    print("  WARNING: <90% coverage of the training year. The HRRR model would see")
    print("  many zero-HRRR samples. Let the fetch finish before running Path B.")
    sys.exit(3)
print("  Coverage OK.")
PYEOF
echo ""

# --- build the sequential command run inside tmux ---
# Each step appends a clear banner + exit status to its log. `set -e` inside the
# tmux shell stops the chain if a step fails, so a broken train won't trigger an
# eval on a missing checkpoint.
read -r -d '' SEQ <<EOF || true
set -e
cd "$ROOT"
echo "==== PATH B START \$(date) ===="

echo "---- [1/4] train baseline (13ch) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_base \
    2>&1 | tee logs/pathB_train_base.log

echo "---- [2/4] train HRRR (23ch) ----"
$TORCHRUN scripts/train_unet_ddp.py $COMMON_TRAIN --tag pathB_hrrr --use-hrrr \
    2>&1 | tee logs/pathB_train_hrrr.log

echo "---- [3/4] evaluate baseline on full 2024 ----"
$PY scripts/evaluate_leave_station_out.py --variable air_temperature \
    --checkpoint checkpoints/unet_air_temperature_pathB_base.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_eval_base.log

echo "---- [4/4] evaluate HRRR on full 2024 ----"
$PY scripts/evaluate_leave_station_out.py --variable air_temperature \
    --checkpoint checkpoints/unet_air_temperature_pathB_hrrr.pt \
    --start $EVAL_START --end $EVAL_END \
    2>&1 | tee logs/pathB_eval_hrrr.log

echo "==== PATH B DONE \$(date) ===="
echo ""
echo "Compare the two scorecards (focus on >=450m highland + DJF/SON):"
echo "  baseline: logs/pathB_eval_base.log"
echo "  hrrr:     logs/pathB_eval_hrrr.log"
EOF

# launch detached; keep the pane alive after completion so you can read the tail
tmux new-session -d -s "$SESSION" "$SEQ; echo; echo '(Path B finished — press enter to close)'; read"

echo "Launched Path B in tmux session '$SESSION'."
echo "  Watch:    tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  Tail a step:  tail -f logs/pathB_train_hrrr.log"
echo "  Kill:     tmux kill-session -t $SESSION"
