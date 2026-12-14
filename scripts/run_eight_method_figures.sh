#!/usr/bin/env bash
# run_eight_method_figures.sh
# ===========================
# One tmux launch -> for each requested date, run ALL EIGHT interpolation methods
# (bilinear, nearest, idw, linear, rbf, linear_rbf, oi, kriging) and produce:
#
#   (1) a combined CSV (all 8 methods + ML + MRMS as columns) on the KY crop
#   (2) full-field colorfill-contour PDFs (ML + 8 methods, +MRMS for precip)
#   (3) ML-minus-method difference PDFs (ML vs HRRR methods and vs obs methods)
#
# and, for the full 2025 year, the aggregate mean / spread / RMSE difference maps
# per method via generate_seasonal_figures.py --mode year.
#
# Everything is on the tight Kentucky crop (KY bounds + MARGIN degrees).
#
# Dates handled (edit DATES / set DO_YEAR=0 to skip the year aggregate):
#   2025-02-07T00   (winter)
#   2025-05-08T21   (spring)
#   2025-08-20T21   (summer)
#   2025-09-25T03   (early fall)
#   entire 2025     (aggregate)
#
# Usage:
#   bash scripts/run_eight_method_figures.sh
#   MARGIN=0.2 STRIDE=6 bash scripts/run_eight_method_figures.sh
#   DO_YEAR=0 bash scripts/run_eight_method_figures.sh     # skip the year aggregate
#
# Attach:  tmux attach -t eight_method

set -uo pipefail

SESSION="eight_method"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

# ---- knobs ----
MARGIN="${MARGIN:-0.2}"
STRIDE="${STRIDE:-1}"
DO_YEAR="${DO_YEAR:-1}"
YEAR="${YEAR:-2025}"

DATES=(
  2025-02-07T00
  2025-05-08T21
  2025-08-20T21
  2025-09-25T03
)
VARS=(air_temperature dew_point station_pressure solar_radiation wind_speed precip)

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/eight_method_$TS}"

# ---------- relaunch inside tmux ----------
if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching 8-method figures in tmux '$SESSION'"
  echo "  dates: ${DATES[*]}   year_agg=$DO_YEAR   margin=$MARGIN   stride=$STRIDE"
  echo "  logs -> $LOGDIR"
  echo "  attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "MARGIN='$MARGIN' STRIDE='$STRIDE' DO_YEAR='$DO_YEAR' YEAR='$YEAR' LOGDIR='$LOGDIR' \
     bash '$0' --inside 2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

# ---------- inside tmux ----------
mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"

hr(){ printf '%s\n' "============================================================"; }
stamp(){ date '+%Y-%m-%d %H:%M:%S'; }
step(){  # name, command...
  local name="$1"; shift
  local log="$LOGDIR/${name}.log"
  echo "  - $name  ($(stamp))"
  set +e; "$@" 2>&1 | tee "$log"; local rc=${PIPESTATUS[0]}; set -e 2>/dev/null || true
  [[ $rc -ne 0 ]] && echo "    !! $name FAILED (rc=$rc); continuing.  see $log" || echo "    ok $name"
}

hr
echo " EIGHT-METHOD FIGURE PIPELINE  started $(stamp)"
echo " dates: ${DATES[*]}   year_agg=$DO_YEAR   margin=$MARGIN   stride=$STRIDE"
echo " logs -> $LOGDIR"
hr

# ============================================================ per-date
for D in "${DATES[@]}"; do
  DTAG="${D//:/}"
  echo
  echo ">>> DATE $D  ($(stamp))"

  # (1) combined CSV: all 8 methods + ML + MRMS as columns, KY crop
  step "csv_${DTAG}" \
    python scripts/make_combined_csv.py --time "$D" --variables "${VARS[@]}" --margin "$MARGIN"

  # (2)+(3) full fields + ML-difference figures for all 8 methods, KY crop
  step "figs_${DTAG}" \
    python scripts/generate_ky_crop_figures.py --time "$D" --variables "${VARS[@]}" --margin "$MARGIN"
done

# ============================================================ 2025 year aggregate
if [[ "$DO_YEAR" == "1" ]]; then
  echo
  echo ">>> YEAR AGGREGATE $YEAR (mean / spread / RMSE per method)  ($(stamp))"
  # generate_seasonal_figures covers the obs+HRRR methods with mean/spread/RMSE.
  # --crop + --cached make stride-1 (full diurnal coverage) tractable (~1-2 days
  # on the server): the KY-crop grid and geometry caching give ~10x on obs methods.
  step "year_${YEAR}" \
    python scripts/generate_seasonal_figures.py --mode year --year "$YEAR" --stride "$STRIDE" \
      --crop --cached --variables "${VARS[@]}"
fi

hr
echo " EIGHT-METHOD FIGURE PIPELINE  finished $(stamp)"
echo " combined CSVs -> outputs/interp_csvs/combined_interp_<date>.csv"
echo " KY-crop figs  -> outputs/ky_crop_figures/  (fig_field_*, fig_diff_*)"
echo " year aggregate-> outputs/seasonal_figures/ (fig_aggmean/aggspread/aggrmse_*)"
echo " logs          -> $LOGDIR"
hr
