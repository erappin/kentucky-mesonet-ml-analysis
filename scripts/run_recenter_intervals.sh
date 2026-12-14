#!/usr/bin/env bash
# run_recenter_intervals.sh  (Paper B review item 1, 2026-11-30)
#
# Recenters the calibrated intervals on the Paper A stacked analysis using
# parquets that already exist. CPU only, under a minute for all four runs, so
# no tmux and no smoke gate: recenter_intervals.py carries its own hard gates
# (rebuilt stack RMSE must match Paper A, join coverage, obs agreement) and
# stops before writing anything if one fails.
#
#   cd ~/mesonet_interpolation
#   bash scripts/run_recenter_intervals.sh
#
# Extra arguments pass through to every run, e.g. --calib-end 2025-05-01.
set -euo pipefail

REPO="${REPO:-$HOME/mesonet_interpolation}"
source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u
cd "$REPO"

echo "ARGV: $0 $*"
echo "host $(hostname)  $(date -u +%FT%TZ)"
S=scripts/recenter_intervals.py
md5sum "$S"
grep -q "Paper B review item 1" "$S" || { echo "FATAL: $S is stale or missing" >&2; exit 1; }
python -m py_compile "$S"

OUT=results_partb/recenter
LOG=outputs/logs/recenter
mkdir -p "$OUT" "$LOG"

# preflight: every input must exist before anything runs
for VAR in air_temperature station_pressure; do
  for Y in 2024 2025; do
    for TAG in lgbm hrrr; do
      F="outputs/reports/preds_${VAR}_${Y}-01-01_$((Y + 1))-01-01_${TAG}.parquet"
      [ -s "$F" ] || { echo "FATAL: missing $F" >&2; exit 1; }
    done
  done
  for PFX in "" flow_euler2_; do
    ls outputs/loo_members/${PFX}${VAR}_2025_members_rank*.parquet >/dev/null 2>&1 \
      || { echo "FATAL: no member parquets for '${PFX}${VAR}'" >&2; exit 1; }
  done
done
echo "preflight OK"

# diffusion for both variables, then two-step flow matching
# (the operational pick for pressure, the budget alternative for temperature)
for CFG in ":air_temperature" ":station_pressure" \
           "flow_euler2_:station_pressure" "flow_euler2_:air_temperature"; do
  PFX="${CFG%%:*}"
  VAR="${CFG##*:}"
  TAG="${PFX:-diffusion_}"
  TAG="${TAG%_}"
  echo
  echo "=================== ${VAR} | ${TAG} ==================="
  python "$S" --variable "$VAR" --member-prefix "$PFX" --outdir "$OUT" --figures "$@" \
    2>&1 | tee "$LOG/${VAR}_${TAG}.log"
done

echo
echo "=================== ALL DONE: summaries ==================="
grep -h -A5 "^SUMMARY" "$LOG"/*.log
echo
echo "Paste everything from 'Stage R' down for each run, or upload $LOG/*.log"
