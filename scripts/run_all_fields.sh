#!/usr/bin/env bash
# run_all_fields.sh
# Produce the SEVEN missing analysis fields (precip already done) for BOTH years,
# native 500m, stride-3, via the generalized producer. ~3-4 s/hour/var =>
# ~3 h/var/year => ~7 vars x 2 years x ~3h ~= a long compute session. tmux, env-safe.
set -euo pipefail
SESSION="field_grid"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
LOG="$ROOT/logs/field_grid_$(date +%Y%m%d_%H%M%S).log"

STRIDE="${STRIDE:-1}"    # every hour (needed for the stride-1 diurnal year aggregate)
# tile overlap (cells) for feather-blended stitching -> removes tile-seam
# discontinuities in the U-Net field. 96 = wide, smooth blend (~2x more tiles
# than overlap 0). Set OVERLAP=0 for the old hard-stitched behavior.
OVERLAP="${OVERLAP:-96}"
# seven variables that still need analysis fields (precip already produced)
VARS=(air_temperature dew_point station_pressure solar_radiation wind_u wind_v relative_humidity)
# add wind_gust_5min here too if you want the gust analysis:
# VARS+=(wind_gust_5min)

if [[ -z "${TMUX:-}" ]]; then
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "session exists; tmux attach -t $SESSION"; exit 1; }
  mkdir -p "$ROOT/logs"
  tmux new-session -d -s "$SESSION" "bash '$0' --inside 2>&1 | tee '$LOG'"
  echo "launched. attach: tmux attach -t $SESSION   log: $LOG"
  exit 0
fi

source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"

echo "============================================================"
echo " ALL-FIELD PRODUCTION -- 7 vars x 2 years, native 500m, stride $STRIDE"
echo " started $(date)"
echo "============================================================"

for Y in 2025 2024; do
  for V in "${VARS[@]}"; do
    echo
    echo ">>> ===== $V $Y ====="
    echo ">>> $(date)"
    python scripts/produce_field_grid.py --variable "$V" --year "$Y" --stride-hours "$STRIDE" --overlap "$OVERLAP"
  done
done

echo
echo "============================================================"
echo " DONE $(date)"
echo " analysis_<var>_hourly_{2024,2025}.zarr in outputs/precip_analysis/"
echo " Next: re-run make_interp_csvs.py + the plot scripts; the ML columns"
echo " and the field-difference documents now populate for all variables."
echo "============================================================"
