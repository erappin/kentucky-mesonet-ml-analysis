#!/usr/bin/env bash
# Shared configuration for the final 3-year training+eval package.
# Sourced by run_train_3yr.sh, run_eval_3yr.sh, run_fetch_2025.sh.
# Single source of truth for the variable set and the train/val/test split.

ROOT="$HOME/mesonet_interpolation"
PY="python"
TORCHRUN="torchrun --standalone --nproc_per_node=2"

# All nine base-model variables. precip and wind_gust_5min are auto-routed to
# the CRPS-quantile path by the training driver (is_quantile_variable); the rest
# train with MSE. No per-variable flags needed here.
VARIABLES=(
  air_temperature
  dew_point
  relative_humidity
  station_pressure
  solar_radiation
  wind_u
  wind_v
  precip
  wind_gust_5min
)

# Tag that isolates the final package checkpoints from the pathB scaffolding.
TAG="final3yr"

# Train 2021-2023, validate (checkpoint-select) on 2024, test on 2025.
TRAIN_START="2021-01-01T00"; TRAIN_END="2024-01-01T00"
VAL_START="2024-01-01T00";   VAL_END="2025-01-01T00"
# Full-year eval windows (date-only for the evaluator):
EVAL_VAL_START="2024-01-01";  EVAL_VAL_END="2025-01-01"   # validation year
EVAL_TEST_START="2025-01-01"; EVAL_TEST_END="2026-01-01"  # test year

# Proven hyperparameters (match the pathB recipe). Bump EPOCHS/SAMPLES only if
# the 3-year val loss is still descending at the end of a run.
EPOCHS=80
PER_GPU_BATCH=8
SAMPLES_PER_EPOCH=4000
WORKERS=8

HRRR_ZARR="$ROOT/data/cache/hrrr/covariate_hrrr.zarr"
CKPT_DIR="$ROOT/checkpoints"
DONE_DIR="$ROOT/checkpoints/.package_markers"   # resumability markers
REPORT_DIR="$ROOT/outputs/reports"
LOG_DIR="$ROOT/logs"

mkdir -p "$DONE_DIR" "$LOG_DIR"

# --- helper: does the HRRR cube cover [start,end)? prints coverage, returns
# 0 if >=99% present, 1 otherwise. Used by preflights to gate HRRR work.
hrrr_coverage() {  # args: START_DATE END_DATE (YYYY-MM-DD)
  local s="$1" e="$2"
  "$PY" - "$HRRR_ZARR" "$s" "$e" <<'PYEOF'
import sys, numpy as np
path, s, e = sys.argv[1], sys.argv[2], sys.argv[3]
ts, te = np.datetime64(s), np.datetime64(e)
expected = int((te - ts) / np.timedelta64(1, "h"))
try:
    import zarr
    t = zarr.open(path, mode="r")["time"]; raw = np.asarray(t[:])
    if np.issubdtype(raw.dtype, np.datetime64):
        tt = raw.astype("datetime64[ns]")
    else:
        units = dict(t.attrs).get("units", ""); word, _, since = units.partition(" since ")
        epoch = np.datetime64(since.strip().split(".")[0].split("+")[0].replace("T", " "))
        u = {"days":"D","hours":"h","minutes":"m","seconds":"s"}.get(word.strip(), "h")
        tt = (epoch + raw.astype(f"timedelta64[{u}]")).astype("datetime64[ns]")
    tt = tt.astype("datetime64[ns]")
    have = int(((tt >= ts) & (tt < te)).sum())
    cov = 100.0 * have / max(expected, 1)
    print(f"  HRRR {s}..{e}: {have}/{expected} hours ({cov:.1f}%)")
    sys.exit(0 if cov >= 99.0 else 1)
except FileNotFoundError:
    print(f"  HRRR store not found ({path})"); sys.exit(1)
except Exception as ex:
    print(f"  HRRR store unreadable ({ex})"); sys.exit(1)
PYEOF
}

# --- helper: verify the code fixes the package depends on are installed.
verify_code_present() {
  local tds="$ROOT/src/data/tile_dataset.py"
  local q="$ROOT/src/training/quantile.py"
  local ok=0
  grep -q 'phys = phys / 100.0' "$tds" || { echo "MISSING: pressure Pa->hPa fix"; ok=1; }
  grep -q 'def solar_cos_zenith' "$tds" || { echo "MISSING: solar cos_sza fix"; ok=1; }
  grep -q '"csk"' "$tds" || { echo "MISSING: clear-sky-ratio normalization"; ok=1; }
  grep -q '"wind_u": "wind_u"' "$tds" || { echo "MISSING: wind_u/wind_v derived vars"; ok=1; }
  grep -q '"wind_u": "u10"' "$tds" || { echo "MISSING: wind u10/v10 residual mapping"; ok=1; }
  [[ -f "$q" ]] || { echo "MISSING: src/training/quantile.py"; ok=1; }
  grep -q 'from src.training.quantile import' "$ROOT/scripts/train_unet_ddp.py" \
    || { echo "MISSING: train driver quantile import"; ok=1; }
  grep -q 'report_tag\|report-tag' "$ROOT/scripts/evaluate_leave_station_out.py" \
    || { echo "MISSING: evaluator --report-tag"; ok=1; }
  return $ok
}
