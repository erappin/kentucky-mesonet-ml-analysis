#!/usr/bin/env bash
# run_recenter_compare.sh  (Paper B review item 1, v2, 2026-11-30)
#
# Compares spread choices for stack-centered intervals on strata common to every
# method. Needs recenter_intervals.py (v1) beside recenter_compare.py in scripts/.
# CPU only, under a minute per variable.
#
#   cd ~/mesonet_interpolation
#   bash scripts/run_recenter_compare.sh
set -euo pipefail

REPO="${REPO:-$HOME/mesonet_interpolation}"
source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u
cd "$REPO"

echo "ARGV: $0 $*"
echo "host $(hostname)  $(date -u +%FT%TZ)"
md5sum scripts/recenter_compare.py scripts/recenter_intervals.py
grep -q "Paper B review item 1, v2" scripts/recenter_compare.py || { echo "FATAL: recenter_compare.py stale or missing" >&2; exit 1; }
grep -q "Paper B review item 1" scripts/recenter_intervals.py || { echo "FATAL: recenter_intervals.py missing" >&2; exit 1; }
python -m py_compile scripts/recenter_compare.py scripts/recenter_intervals.py

OUT=results_partb/recenter_compare
LOG=outputs/logs/recenter
mkdir -p "$OUT" "$LOG"

for VAR in station_pressure air_temperature; do
  echo
  echo "=================== ${VAR} ==================="
  python scripts/recenter_compare.py --variable "$VAR" --outdir "$OUT" --figures "$@" \
    2>&1 | tee "$LOG/compare_${VAR}.log"
done

echo
echo "=================== ALL DONE ==================="
echo "Upload $LOG/compare_station_pressure.log and $LOG/compare_air_temperature.log"
