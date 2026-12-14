#!/usr/bin/env bash
# Part B deliverable (i): distributional evaluation of the trained EDM checkpoints.
#
# MANUSCRIPT CONVENTION (do not change without updating the Part B handoff):
#   PRIMARY numbers = 2025-only (matches Part A's held-out-year convention):
#     explicit 2025 parquet, CQR calibrated on early 2025 (< 2025-05-01),
#     tested on late 2025.
#   SECONDARY numbers = pooled 2024+2025 (glob), reported only as context.
#   Directories: *_2025only = primary; *_pooled = secondary.
#
# Two stages:
#   STAGE 0 (zero GPU time): Gaussian interim scores from the EXISTING verdict
#            parquets (y_pred + y_spread) in outputs/reports/.
#   STAGE 1 (after run_partb_members.sh): full ensemble scores from the member
#            parquets in outputs/loo_members/.
set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

# CQR calibration split: calibrate Jan-Apr 2025, test May-Dec 2025.
CALIB_END="2025-05-01T00:00:00"
VARS="air_temperature station_pressure"

# ---------------- STAGE 0: Gaussian interim (existing verdict parquets) ------
for VAR in $VARS; do
  # PRIMARY: 2025-only
  OUT=results_partb/dist_eval_gaussian_2025only
  mkdir -p "$OUT"
  echo "=== STAGE 0 (gaussian, 2025-only PRIMARY): $VAR ==="
  python scripts/eval_distributions.py \
      --parquet "outputs/reports/preds_${VAR}_2025-01-01_2026-01-01_diffusion.parquet" \
      --variable "$VAR" --gaussian \
      --outdir "$OUT" \
      --levels 50,80,90,95 \
      --calib-end "$CALIB_END" \
      --figures \
      2>&1 | tee "$OUT/eval_${VAR}.log"

  # SECONDARY: pooled 2024+2025 (context only)
  OUT=results_partb/dist_eval_gaussian_pooled
  mkdir -p "$OUT"
  echo "=== STAGE 0 (gaussian, pooled 2024+2025 secondary): $VAR ==="
  python scripts/eval_distributions.py \
      --parquet "outputs/reports/preds_${VAR}_*_diffusion.parquet" \
      --variable "$VAR" --gaussian \
      --outdir "$OUT" \
      --levels 50,80,90,95 \
      --calib-end "$CALIB_END" \
      --figures \
      2>&1 | tee "$OUT/eval_${VAR}.log"
done

# ---------------- STAGE 1: full ensemble (after the member run) --------------
# Member parquets are produced by scripts/run_partb_members.sh (smoke gate +
# strided 2025 runs for both variables). 2025-only by construction.
OUT_M=results_partb/dist_eval_2025only
mkdir -p "$OUT_M"
for VAR in $VARS; do
  FILES=(outputs/loo_members/${VAR}_*_members*.parquet)
  if [ ! -e "${FILES[0]}" ]; then
    echo "=== STAGE 1: $VAR skipped (no member parquets yet; run scripts/run_partb_members.sh) ==="
    continue
  fi
  echo "=== STAGE 1 (ensemble, 2025-only PRIMARY): $VAR ==="
  python scripts/eval_distributions.py \
      --parquet "outputs/loo_members/${VAR}_*_members*.parquet" \
      --variable "$VAR" \
      --outdir "$OUT_M" \
      --levels 50,80,90,95 \
      --calib-end "$CALIB_END" \
      --figures \
      2>&1 | tee "$OUT_M/eval_${VAR}.log"
done

echo "done."
echo "  PRIMARY (manuscript): results_partb/dist_eval_gaussian_2025only + results_partb/dist_eval_2025only"
echo "  SECONDARY (context):  results_partb/dist_eval_gaussian_pooled"
