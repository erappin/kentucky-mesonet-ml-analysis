#!/usr/bin/env bash
# Fetch HRRR covariates for 2021-2022 (the remaining training years for the full
# 3-year package: 2021-2022-2023 train, 2024 val, 2025 test). Resumable, in a
# detached tmux session so the ~18h download survives SSH drops. Appends to the
# existing store (which already holds 2023-2024).
#
# Usage:
#   bash scripts/run_fetch_2021_2022.sh              # launch detached
#   tmux attach -t hrrrfetch2122                     # watch (Ctrl-b then d)
#   bash scripts/run_fetch_2021_2022.sh --verify-only  # report coverage
#
# Log: logs/fetch_hrrr_2021_2022.log (appended across resumes)

set -euo pipefail

SESSION="hrrrfetch2122"
ROOT="$HOME/mesonet_interpolation"
PY="python"
HRRR_ZARR="$ROOT/data/cache/hrrr/covariate_hrrr.zarr"
START="2021-01-01"
END="2023-01-01"            # exclusive -> covers all of 2021 and 2022
LOG="$ROOT/logs/fetch_hrrr_2021_2022.log"

mkdir -p "$ROOT/logs"
cd "$ROOT"

report_coverage() {
  $PY - "$HRRR_ZARR" "$START" "$END" <<'PYEOF' || true
import sys, numpy as np
path, s, e = sys.argv[1], sys.argv[2], sys.argv[3]
ts, te = np.datetime64(s), np.datetime64(e)
hours_expected = int((te - ts) / np.timedelta64(1, "h"))
try:
    import zarr
    t = zarr.open(path, mode="r")["time"]; raw = np.asarray(t[:])
    if np.issubdtype(raw.dtype, np.datetime64):
        tt = raw.astype("datetime64[ns]")
    else:
        units = dict(t.attrs).get("units",""); word,_,since = units.partition(" since ")
        epoch = np.datetime64(since.strip().split(".")[0].split("+")[0].replace("T"," "))
        u = {"days":"D","hours":"h","minutes":"m","seconds":"s"}.get(word.strip(),"h")
        tt = (epoch + raw.astype(f"timedelta64[{u}]")).astype("datetime64[ns]")
    tt = tt.astype("datetime64[ns]")
    have = int(((tt >= ts) & (tt < te)).sum())
    cov = 100.0 * have / hours_expected
    print(f"  store has {have}/{hours_expected} hours in 2021-2022 ({cov:.1f}%); "
          f"{len(tt)} total hours across all years.")
    sys.exit(0 if cov >= 99.0 else 1)
except FileNotFoundError:
    print(f"  store does not exist yet (0/{hours_expected})."); sys.exit(1)
except Exception as ex:
    print(f"  could not read store ({ex})."); sys.exit(1)
PYEOF
}

if [[ "${1:-}" == "--verify-only" ]]; then
  echo "HRRR coverage for $START .. $END:"
  if report_coverage; then echo "  COMPLETE."; else echo "  incomplete (rerun to continue)."; fi
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"
  echo "Current coverage:"; report_coverage || true
  exit 1
fi

echo "Pre-run coverage:"; report_coverage || true
echo "Starting resumable 2021-2022 fetch in tmux session '$SESSION' ..."

read -r -d '' CMD <<EOF || true
set -e
cd "$ROOT"
echo "==== HRRR 2021-2022 FETCH START \$(date) ===="
$PY scripts/fetch_hrrr.py --start $START --end $END 2>&1 | tee -a "$LOG"
echo "==== HRRR 2021-2022 FETCH FINISHED \$(date) ===="
echo "Final coverage:"
$PY - "$HRRR_ZARR" "$START" "$END" <<'PYV'
import sys, numpy as np, zarr
path, s, e = sys.argv[1], sys.argv[2], sys.argv[3]
ts, te = np.datetime64(s), np.datetime64(e)
hours_expected = int((te - ts) / np.timedelta64(1, "h"))
t = zarr.open(path, mode="r")["time"]; raw = np.asarray(t[:])
if np.issubdtype(raw.dtype, np.datetime64):
    tt = raw.astype("datetime64[ns]")
else:
    units = dict(t.attrs).get("units",""); word,_,since = units.partition(" since ")
    epoch = np.datetime64(since.strip().split(".")[0].split("+")[0].replace("T"," "))
    u = {"days":"D","hours":"h","minutes":"m","seconds":"s"}.get(word.strip(),"h")
    tt = (epoch + raw.astype(f"timedelta64[{u}]")).astype("datetime64[ns]")
tt = tt.astype("datetime64[ns]"); have = int(((tt>=ts)&(tt<te)).sum())
print(f"  {have}/{hours_expected} hours ({100.0*have/hours_expected:.1f}%). "
      + ("COMPLETE." if have/hours_expected>=0.99 else "INCOMPLETE - rerun to resume."))
PYV
EOF

tmux new-session -d -s "$SESSION" "$CMD; echo; echo '(fetch finished - press enter to close)'; read"

echo "Launched. Useful commands:"
echo "  watch:    tmux attach -t $SESSION        (detach: Ctrl-b then d)"
echo "  tail:     tail -f $LOG"
echo "  coverage: bash scripts/run_fetch_2021_2022.sh --verify-only"
echo "  kill:     tmux kill-session -t $SESSION"
echo ""
echo "This runs INDEPENDENTLY of GPU work -- safe to run while building/training wind."
