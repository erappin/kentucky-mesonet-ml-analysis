#!/usr/bin/env bash
# run_recenter_v3.sh  (Paper B review item 1, v3 short list, 2026-11-30)
#
# Short list x four calibration schemes x block bootstrap, with the decision
# rule applied by the script. Needs recenter_intervals.py beside
# recenter_v3.py in scripts/. CPU only, about a minute per variable.
#
#   cd ~/mesonet_interpolation
#   bash scripts/run_recenter_v3.sh
set -euo pipefail

REPO="${REPO:-$HOME/mesonet_interpolation}"
source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u
cd "$REPO"

echo "ARGV: $0 $*"
echo "host $(hostname)  $(date -u +%FT%TZ)"
md5sum scripts/recenter_v3.py scripts/recenter_intervals.py
grep -q "v3 short list" scripts/recenter_v3.py || { echo "FATAL: recenter_v3.py stale or missing" >&2; exit 1; }
grep -q "Paper B review item 1" scripts/recenter_intervals.py || { echo "FATAL: recenter_intervals.py missing" >&2; exit 1; }
python -m py_compile scripts/recenter_v3.py scripts/recenter_intervals.py

OUT=results_partb/recenter_v3
LOG=outputs/logs/recenter
mkdir -p "$OUT" "$LOG"

for VAR in station_pressure air_temperature; do
  echo
  echo "=================== ${VAR} ==================="
  python scripts/recenter_v3.py --variable "$VAR" --outdir "$OUT" --figures "$@" \
    2>&1 | tee "$LOG/v3_${VAR}.log"
done

echo
echo "=================== ALL DONE ==================="
grep -h -A4 "^PRE-STATED RULE" "$LOG"/v3_*.log
echo
echo "Upload $LOG/v3_station_pressure.log and $LOG/v3_air_temperature.log"
