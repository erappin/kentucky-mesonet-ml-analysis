#!/usr/bin/env bash
# run_5d_pipeline.sh - Part B 5d master pipeline. Run from the repo root:
#     bash scripts/run_5d_pipeline.sh
# Self-launches into detached tmux session '5d_pipeline'. Monitor with EITHER:
#     tmux attach -t 5d_pipeline
#     tail -f outputs/logs/5d_pipeline/pipeline.log
#
# Stages (each idempotent; safe to relaunch after any interruption):
#   1. full-window solar-proxy build (resumes past done hours) + completion
#      audit + the satellite-handoff SEAM check
#   2. trainer patch (no-op if applied) + the solar A/B campaign
#      (run_solar_ab.sh runs INLINE inside this session: smoke, arm A
#      goesbase, arm B goes)
#   3. eval staging: verifies both checkpoints and prints the one remaining
#      dependency (the Part A LOO ablation script upload) for the paired
#      evaluation and Table 5.
set -euo pipefail

SESSION=5d_pipeline
# session hygiene strictly BEFORE the self-wrap (Part A ledger lesson)
if [ -z "${TMUX:-}" ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$SESSION' already exists." >&2
    echo "  attach:  tmux attach -t $SESSION" >&2
    exit 1
  fi
  for S in proxy_build solar_ab; do
    if tmux has-session -t "$S" 2>/dev/null; then
      echo "ERROR: session '$S' is running; this pipeline supersedes it." >&2
      echo "  inspect then:  tmux kill-session -t $S" >&2
      exit 1
    fi
  done
  mkdir -p outputs/logs/5d_pipeline
  SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  tmux new-session -d -s "$SESSION" -c "$PWD" \
    "bash '$SELF' 2>&1 | tee -a outputs/logs/5d_pipeline/pipeline.log"
  echo "launched in detached tmux session '$SESSION' (cwd: $PWD)"
  echo "monitor with EITHER of:"
  echo "  tmux attach -t $SESSION"
  echo "  tail -f outputs/logs/5d_pipeline/pipeline.log"
  exit 0
fi

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

# ARGV/config echo (Part A ledger lesson: reproduction = same argv)
echo "=== 5d PIPELINE START: $(date -u '+%Y-%m-%dT%H:%MZ') ==="
echo "  cwd=$PWD"
echo "  proxy: build_solar_proxy.py (full window, defaults c_tau=7.7 alpha_bar=0.5)"
echo "  A/B:   run_solar_ab.sh (train 2024, val 2025Q1, arms goesbase/goes)"

# --------------------------- STAGE 1: proxy ----------------------------------
echo "=== STAGE 1a: full-window proxy build (resumes past done hours) ==="
python -u scripts/build_solar_proxy.py build 2>&1 | tee -a outputs/logs/5d_pipeline/proxy_build.log

echo "=== STAGE 1b: proxy completion audit ==="
python - <<'PY'
import sys
import numpy as np
import zarr
root = zarr.open("data/cache/covariate_goes.zarr", mode="r")
n = len(root["time"])
done = root["proxy_done"].attrs
n_done = len(list(done))
print(f"  proxy_done markers: {n_done} / {n} canonical hours")
if n_done < n - 20:
    print("ERROR: proxy build incomplete; investigate before the A/B.",
          file=sys.stderr)
    sys.exit(1)
idx = np.linspace(0, n - 1, 80).astype(int)
fr = float(np.mean([np.asarray(root["swdn_proxy_valid"][i]).mean() for i in idx]))
print(f"  sampled validity fraction: {fr:.3f} (night counts as valid zero)")
assert fr > 0.8, "validity suspiciously low"
print("  proxy audit OK")
PY

echo "=== STAGE 1c: satellite-handoff seam check (2025-04-04 +/- 30 d) ==="
python scripts/build_solar_proxy.py seam 2>&1 | tee outputs/logs/5d_pipeline/seam.log

# --------------------------- STAGE 2: A/B ------------------------------------
echo "=== STAGE 2a: trainer patch (idempotent) ==="
python scripts/patch_train_unet_goes.py

echo "=== STAGE 2b: solar A/B campaign (inline; smoke -> arm A -> arm B) ==="
bash scripts/run_solar_ab.sh

# --------------------------- STAGE 3: eval staging ---------------------------
echo "=== STAGE 3: evaluation staging ==="
for CK in checkpoints/unet_solar_radiation_goesbase.pt \
          checkpoints/unet_solar_radiation_goes.pt; do
  [ -s "$CK" ] && echo "  present: $CK ($(du -h "$CK" | cut -f1))" \
               || { echo "ERROR: missing $CK" >&2; exit 1; }
done
mkdir -p results_partb/solar_ab
cat <<'TXT'

=== 5d PIPELINE COMPLETE THROUGH TRAINING ===
Both A/B checkpoints exist. ONE dependency remains for Table 5:
  upload the Part A LOO ablation script (the one the Table 2 closure reran
  with frozen checkpoints and --dump-predictions). The paired evaluation
  runner will drive it for both arms on identical 2025 protocol; Table 5
  then inherits the Part A per-season bias-free definition for continuity.
Seam-check numbers for the Section 3b continuity sentence are in
outputs/logs/5d_pipeline/seam.log.
TXT
echo "=== 5d PIPELINE END: $(date -u '+%Y-%m-%dT%H:%MZ') ==="
