#!/usr/bin/env bash
# run_pressure_lengthscale_sweep.sh
# ---------------------------------------------------------------------
# Confirm empirically that pressure OI cannot beat NN: sweep the OI
# correlation length from short to long. If OI RMSE -> NN RMSE (~3.0) as
# L shrinks, that proves the innovations carry no spatial signal beyond
# the already-elevation-resolved HRRR sp background -- i.e. OI spreading
# only injects outlier error, so NN is the right pressure baseline.
#
# Writes a per-L line you can read straight off; does NOT overwrite the
# main baseline CSV at each step (uses a throwaway out dir per L is not
# needed since we only read the logged RMSE, but we DO let the last/longest
# run leave the canonical CSV; order ascending so 60km is last = canonical).
#
# NOTE: altitude-reduction is NOT used here -- the one-hour innovation table
# showed HRRR sp is already elevation-resolved, so reduction was a no-op on a
# non-problem. This sweep tests the ACTUAL mechanism (outlier spreading).
#
# ~18 min per length scale x4 = ~70 min. tmux, env-safe.
set -euo pipefail
SESSION="press_sweep"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"
LOG="$ROOT/logs/pressure_sweep_$(date +%Y%m%d_%H%M%S).log"

# ascending so the canonical 60km run is LAST and leaves the final CSV in place
LENGTH_SCALES="5000 10000 25000 60000"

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
echo " PRESSURE OI length-scale sweep (no altitude-reduction)"
echo " L values (m): $LENGTH_SCALES"
echo " Reading: does OI RMSE converge to NN RMSE (~3.00) as L shrinks?"
echo " started $(date)"
echo "============================================================"

for L in $LENGTH_SCALES; do
  echo
  echo ">>> ===== length_scale = ${L} m ====="
  python scripts/hrrr_baselines.py --variables pressure --length-scale "$L"
done

echo
echo "============================================================"
echo " SWEEP DONE $(date)"
echo " Read each 'pressure (n=...): NN RMSE=... | OI RMSE=...' line above."
echo " EXPECT: OI RMSE decreases toward NN's 3.00 as L shrinks (5km closest"
echo " to NN). That confirms OI has no spatial signal to add for pressure"
echo " beyond the elevation-resolved HRRR background -> report NN as the"
echo " pressure baseline. NN RMSE is identical across all runs (L doesn't"
echo " affect NN); only OI changes."
echo "============================================================"
