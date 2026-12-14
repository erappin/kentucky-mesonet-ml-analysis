#!/usr/bin/env bash
# run_full_pipeline.sh
# =====================
# One launch -> the entire remaining pipeline, in tmux, in dependency order:
#
#   STAGE 1  produce the 7 non-precip ML analysis fields (both years) via the
#            generalized producer. This is the long compute (~40h at stride-3).
#            2025 is done first so the figure hour becomes available early.
#   STAGE 2  regenerate the per-method interp CSVs for the chosen hour (now with
#            the OI timezone fix and all ML columns populated).
#   STAGE 3  interpolate the raw mesonet observations to 500 m, per variable.
#   STAGE 4  run every plotter / figure generator for the chosen hour:
#              plot_method_fields.py, plot_method_differences.py,
#              plot_obs_difference_contours.py, generate_all_figures.py
#
# Each stage logs to its own file and a failure in one variable/step does NOT
# abort the rest (set +e around the inner loops); the master log records what
# succeeded. Precip is already produced and is skipped in Stage 1.
#
# Usage:
#   bash scripts/run_full_pipeline.sh                       # default hour + both years
#   HOUR='2025-05-08T21' bash scripts/run_full_pipeline.sh  # override the figure hour
#   STRIDE=6 bash scripts/run_full_pipeline.sh              # coarser (faster) analyses
#   YEARS='2025' bash scripts/run_full_pipeline.sh          # only 2025 analyses
#   SKIP_ANALYSES=1 bash scripts/run_full_pipeline.sh       # jump to CSV/plots (analyses already done)
#
# Attach:  tmux attach -t full_pipeline
# Detach:  Ctrl-b then d

set -uo pipefail

SESSION="full_pipeline"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

# ---- configurable knobs (env-overridable) ----
HOUR="${HOUR:-2025-05-08T21}"
STRIDE="${STRIDE:-3}"
OVERLAP="${OVERLAP:-96}"    # U-Net tile overlap (cells) for feather-blended stitching
YEARS="${YEARS:-2025 2024}"
OBS_METHOD="${OBS_METHOD:-idw}"
SKIP_ANALYSES="${SKIP_ANALYSES:-0}"

# variables that still need analysis fields (precip already produced)
FIELD_VARS=(air_temperature dew_point station_pressure solar_radiation wind_u wind_v relative_humidity)
# variables for the figure/plot stage (CSV/plot column names; wind_speed from u/v; precip included)
PLOT_VARS=(air_temperature dew_point station_pressure solar_radiation wind_speed precip)
# variables for the obs interpolation (must be real observed vars; wind_speed derived from u/v)
OBS_VARS=(air_temperature dew_point station_pressure solar_radiation wind_speed precip)

TS="$(date +%Y%m%d_%H%M%S)"
# LOGDIR is computed by the OUTER launch and passed into the tmux env; the inner
# run must reuse it (:- keeps the passed value), not recompute a second directory.
LOGDIR="${LOGDIR:-$ROOT/logs/pipeline_$TS}"

# ---------- relaunch inside tmux if not already there ----------
if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' already exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching full pipeline in tmux session '$SESSION'"
  echo "  hour=$HOUR  stride=$STRIDE  years=$YEARS  obs_method=$OBS_METHOD  skip_analyses=$SKIP_ANALYSES"
  echo "  logs -> $LOGDIR"
  echo "  attach: tmux attach -t $SESSION"
  # pass the resolved knobs into the tmux env so the inner run matches
  tmux new-session -d -s "$SESSION" \
    "HOUR='$HOUR' STRIDE='$STRIDE' OVERLAP='$OVERLAP' YEARS='$YEARS' OBS_METHOD='$OBS_METHOD' \
     SKIP_ANALYSES='$SKIP_ANALYSES' LOGDIR='$LOGDIR' bash '$0' --inside \
     2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

# ---------- inside tmux from here ----------
mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"

hr() { printf '%s\n' "============================================================"; }
stamp() { date '+%Y-%m-%d %H:%M:%S'; }

hr
echo " FULL PIPELINE  started $(stamp)"
echo " hour=$HOUR  stride=$STRIDE  years=$YEARS  obs_method=$OBS_METHOD"
echo " logs -> $LOGDIR"
hr

# ============================================================ STAGE 1
if [[ "$SKIP_ANALYSES" == "1" ]]; then
  echo ">>> STAGE 1 skipped (SKIP_ANALYSES=1)"
else
  echo ">>> STAGE 1: produce 7 non-precip analyses  ($(stamp))"
  for Y in $YEARS; do
    for V in "${FIELD_VARS[@]}"; do
      echo
      echo "  --- $V $Y  ($(stamp)) ---"
      LOG="$LOGDIR/stage1_${V}_${Y}.log"
      set +e
      python scripts/produce_field_grid.py --variable "$V" --year "$Y" --stride-hours "$STRIDE" --overlap "$OVERLAP" \
        2>&1 | tee "$LOG"
      rc=${PIPESTATUS[0]}
      set -e 2>/dev/null || true
      if [[ $rc -ne 0 ]]; then
        echo "  !! $V $Y FAILED (rc=$rc); continuing.  see $LOG"
      else
        echo "  ok $V $Y"
      fi
    done
  done
  echo ">>> STAGE 1 done ($(stamp))"
fi

# ============================================================ STAGE 2
echo
echo ">>> STAGE 2: regenerate interp CSVs for $HOUR  ($(stamp))"
set +e
python scripts/make_interp_csvs.py --time "$HOUR" 2>&1 | tee "$LOGDIR/stage2_csvs.log"
echo "  (check the log for 'OI innovations for <var>: NN stations' confirming OI engaged)"
set -e 2>/dev/null || true

# ============================================================ STAGE 3
echo
echo ">>> STAGE 3: interpolate mesonet observations to 500 m  ($(stamp))"
for V in "${OBS_VARS[@]}"; do
  LOG="$LOGDIR/stage3_obs_${V}.log"
  set +e
  python scripts/interp_mesonet_obs.py --time "$HOUR" --variable "$V" --method "$OBS_METHOD" \
    2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  [[ $rc -ne 0 ]] && echo "  !! obs $V failed (rc=$rc); continuing.  see $LOG" || echo "  ok obs $V"
done

# ============================================================ STAGE 4
echo
echo ">>> STAGE 4: plots + figures for $HOUR  ($(stamp))"

run_step() {  # name, command...
  local name="$1"; shift
  local log="$LOGDIR/stage4_${name}.log"
  echo "  - $name"
  set +e
  "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  set -e 2>/dev/null || true
  [[ $rc -ne 0 ]] && echo "    !! $name failed (rc=$rc); continuing.  see $log" || echo "    ok $name"
}

run_step method_fields \
  python scripts/plot_method_fields.py --time "$HOUR"
run_step method_differences \
  python scripts/plot_method_differences.py --time "$HOUR"
run_step obs_diff_contours \
  python scripts/plot_obs_difference_contours.py --time "$HOUR" \
    --variables "${PLOT_VARS[@]}" --method "$OBS_METHOD"
run_step all_figures \
  python scripts/generate_all_figures.py --time "$HOUR" \
    --variables "${PLOT_VARS[@]}" --obs-method "$OBS_METHOD"

hr
echo " FULL PIPELINE  finished $(stamp)"
echo " outputs:"
echo "   analyses  -> outputs/precip_analysis/analysis_<var>_hourly_<year>.zarr"
echo "   CSVs      -> outputs/interp_csvs/interp_<method>_${HOUR//:/}.csv"
echo "   obs CSVs  -> outputs/interp_csvs/mesonet_obs_${OBS_METHOD}_<var>_${HOUR//:/}.nc"
echo "   plots     -> outputs/interp_figs/  (method_fields, method_differences, obs_difference_contours)"
echo "   figures   -> outputs/all_figures/  (individual colorfill-contour PDFs)"
echo " logs        -> $LOGDIR"
hr
