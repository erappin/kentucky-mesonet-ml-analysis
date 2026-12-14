#!/usr/bin/env bash
# run_fix_goes19.sh - restore GOES-19 cloud optical depth (COD) in
# covariate_goes.zarr, rebuild the proxy, and re-evaluate the satellite arm.
#
# v1 ingest kept COD only where DQF <= 1 (GOES-16's "good"), which drops every
# GOES-19 pixel. Rule A (GOES-19's own "good") keeps no cloudy pixel either,
# because GOES-19 flags ice phase, thick and thin cloud as degraded. Rule M
# rejects only the causes GOES-16's good flag also rejected. See
# ingest_goes_v2.py for the rules. Nothing is retrained.
#
# From the repo root:
#   bash scripts/run_fix_goes19.sh rules      read-only rule table, a few minutes, no tmux
#   bash scripts/run_fix_goes19.sh M          fix with rule M, then evaluate (tmux)
#   bash scripts/run_fix_goes19.sh MN         same with rule MN (M + nonconvergence)
#   options after the mode: --here (no tmux), --no-eval (stop after the cube checks)
# Modes A and B also exist; A is refused by the coverage gate.
set -euo pipefail
SELF="$(readlink -f "$0")"
REPO="${REPO:-$HOME/mesonet_interpolation}"
PY="${PY:-python}"
SESSION="fix_goes19"
WIN_START="2025-04-04T15:00"
WIN_END="2026-01-01"
FLOOR=10          # % of cloudy pixels the GOES-19 rule must keep
declare -A WANT=(
  [scripts/ingest_goes_v2.py]=21e4a85414f3801e3564edc679431451
  [scripts/build_solar_proxy.py]=9906b7f40b99a515525c62916cee582a
  [scripts/check_goes19_cod.py]=0eef4601f66fd3310db6a75d55a07d27
  [scripts/partb_open_items.py]=dd2ada1eb759eccab9612c48d3af51bd
  [scripts/run_solar_ab_eval.sh]=a75d7bce7c7b170948ebbcdf4b1db287
  [scripts/make_table5.py]=6c222ba9c81a9834f11b1a234b0c249a
)

MODE="${1:-}"
case "$MODE" in rules|A|B|M|MN) ;; *) echo "usage: bash scripts/run_fix_goes19.sh rules|M|MN [--here] [--no-eval]"; exit 2;; esac
shift
HERE=0; EVAL=1
for a in "$@"; do
  case "$a" in --here) HERE=1;; --no-eval) EVAL=0;; *) echo "unknown option $a"; exit 2;; esac
done
FLAGS="--here"; [[ $EVAL -eq 0 ]] && FLAGS="$FLAGS --no-eval"

if [[ "$MODE" != "rules" && $HERE -eq 0 && -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"; exit 1
  fi
  tmux new-session -d -s "$SESSION" "bash '$SELF' $MODE $FLAGS; echo; echo '[finished] press Enter to close'; read"
  echo "launched in tmux session '$SESSION'. Watch: tmux attach -t $SESSION  (detach: Ctrl-b then d)"
  exit 0
fi

cd "$REPO"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate mesonet-interp; set -u
else
  echo "[warn] conda.sh not found; using $(command -v "$PY")"
fi
mkdir -p outputs/logs
LOG="outputs/logs/fix_goes19_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "ARGV: $SELF $MODE $*"
echo "host: $(hostname)  utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)  repo: $REPO  log: $LOG"
for f in "${!WANT[@]}"; do
  [[ -f "$f" ]] || { echo "FATAL: missing $f"; exit 1; }
  got="$(md5sum "$f" | cut -d' ' -f1)"
  [[ "$got" == "${WANT[$f]}" ]] || { echo "FATAL: $f md5 $got, expected ${WANT[$f]}"; exit 1; }
  echo "md5 ok  $f"
done

echo; echo "==================== 1. CODC quality rules (read-only gate) ===================="
if [[ "$MODE" == "rules" ]]; then
  "$PY" -u scripts/ingest_goes_v2.py dqf-rules
  echo; echo "rules check done. Send $LOG."; exit 0
fi
"$PY" -u scripts/ingest_goes_v2.py dqf-rules --codc-rule "$MODE" --min-cloudy-kept "$FLOOR"

echo; echo "==================== 2. backups of earlier outputs ===================="
bk() { if [[ -f "$1" && ! -f "$2" ]]; then cp -p "$1" "$2"; echo "saved $2"; elif [[ -f "$2" ]]; then echo "kept existing $2"; else echo "absent $1"; fi; }
PQ=outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01_goes.parquet
BUG=outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01_goes_dqfbug.parquet
bk "$PQ" "$BUG"
bk results_partb/solar_ab/table5.csv results_partb/solar_ab/table5_dqfbug.csv
bk results_partb/solar_ab/table5_stations.csv results_partb/solar_ab/table5_stations_dqfbug.csv
bk outputs/logs/solar_ab/eval_goes.log outputs/logs/solar_ab/eval_goes_dqfbug.log
for f in cod_seam_2024_vs_2025 cod_seam_allhours table5_fullprec_bootstrap; do
  bk "results_partb/open_items/$f.csv" "results_partb/open_items/${f}_dqfbug.csv"
done
SNAP="outputs/logs/fix_goes19_g16_snapshot.npz"
"$PY" - "$SNAP" <<'EOF'
import sys, numpy as np, pandas as pd, zarr
root = zarr.open("data/cache/covariate_goes.zarr", mode="r")
t = pd.to_datetime(np.asarray(root["time"]).astype("int64"), utc=True)
keep = {}
for s in ("2024-06-15T18:00", "2025-03-15T18:00", "2025-04-04T14:00"):
    i = int(np.where(t == pd.Timestamp(s, tz="UTC"))[0][0])
    for n in ("cod", "swdn_proxy"):
        if n in root:
            keep[f"{n}_{s[:13]}"] = np.asarray(root[n][i])
np.savez_compressed(sys.argv[1], **keep)
print(f"snapshot of three GOES-16 hours -> {sys.argv[1]}")
EOF

echo; echo "==================== 3. re-ingest COD, GOES-19 hours (rule $MODE) ===================="
"$PY" -u scripts/ingest_goes_v2.py regrid --products CODC --overwrite \
    --start "$WIN_START" --end "$WIN_END" --codc-rule "$MODE"

echo; echo "==================== 4. rebuild the shortwave proxy, same hours ===================="
"$PY" -u scripts/build_solar_proxy.py build --overwrite --start "$WIN_START" --end "$WIN_END"

echo; echo "==================== 5. cube checks ===================="
"$PY" - "$SNAP" <<'EOF'
import sys, numpy as np, pandas as pd, zarr
root = zarr.open("data/cache/covariate_goes.zarr", mode="r")
t = pd.to_datetime(np.asarray(root["time"]).astype("int64"), utc=True)
snap = np.load(sys.argv[1])
bad = [k for k in snap.files
       if not np.array_equal(snap[k], np.asarray(root[k.rsplit("_", 1)[0]][int(np.where(
           t == pd.Timestamp(k.rsplit("_", 1)[1] + ":00", tz="UTC"))[0][0])]), equal_nan=True)]
if bad:
    sys.exit(f"FATAL: GOES-16 hours changed: {bad}")
print("GATE: the three GOES-16 snapshot hours are byte-identical after the fix")
low = []
for s in ("2025-05-15T18:00", "2025-07-15T18:00", "2025-10-15T18:00", "2025-12-15T18:00"):
    i = int(np.where(t == pd.Timestamp(s, tz="UTC"))[0][0])
    a = np.asarray(root["cod"][i]); p = np.asarray(root["swdn_proxy"][i])
    f = 100 * np.isfinite(a).mean()
    top = float(np.nanmax(a)) if np.isfinite(a).any() else 0.0
    print(f"  {s}  cod finite {f:5.1f}%  cod max {top:6.1f}  proxy mean {np.nanmean(p):6.1f} W m-2")
    if f < 0.5 or top <= 1.0:
        low.append(s)
if low:
    sys.exit(f"FATAL: GOES-19 hours without real cloud values: {low}")
print("GATE: GOES-19 hours carry cloud optical depth above 1")
print("rule log in the cube:", dict(root.attrs).get("cod_dqf_rule_log"))
EOF
# reports (not gates): a failure here is printed and the run continues
( "$PY" -u scripts/check_goes19_cod.py --every-day 3 | sed -n '/==== 2/,/==== 3/p' ) \
  || echo "[warn] check_goes19_cod.py report failed"
"$PY" -u scripts/partb_open_items.py cod2024 --no-gate \
  || echo "[warn] partb_open_items.py cod2024 report failed"

if [[ $EVAL -eq 0 ]]; then
  echo; echo "cube fixed with rule $MODE; --no-eval given, stopping. Send $LOG."; exit 0
fi

echo; echo "==================== 6. re-evaluate the satellite arm (rule $MODE) ===================="
if [[ -f "$PQ" ]]; then
  if [[ -f "$BUG" ]] && cmp -s "$PQ" "$BUG"; then
    rm -f "$PQ"; echo "removed $PQ (identical copy kept as $BUG)"
  else
    mv "$PQ" "${PQ%.parquet}_prev_$(date -u +%Y%m%dT%H%M%SZ).parquet"; echo "moved the previous dump aside"
  fi
fi
echo "baseline arm dump is reused (its GOES channels are zeroed, so the fix does not touch it)"
# run it inline: run_solar_ab_eval.sh launches its own tmux session unless TMUX is set
TMUX="${TMUX:-inline}" bash scripts/run_solar_ab_eval.sh
[[ -s "$PQ" ]] || { echo "FATAL: no new satellite-arm dump at $PQ"; exit 1; }
cp -p "$PQ" "${PQ%.parquet}_rule${MODE}.parquet"
cp -p results_partb/solar_ab/table5.csv "results_partb/solar_ab/table5_rule${MODE}.csv"
echo "new dump md5 $(md5sum "$PQ" | cut -d' ' -f1); copies tagged _rule${MODE}"

echo; echo "==================== 7. Table 5 at full precision with block-bootstrap CIs ===================="
"$PY" -u scripts/partb_open_items.py table5
cp -p results_partb/open_items/table5_fullprec_bootstrap.csv \
      "results_partb/open_items/table5_fullprec_bootstrap_rule${MODE}.csv"

echo; echo "==================== 8. next: Fig. 8 ===================="
if [[ -f scripts/make_fig8.py ]]; then
  echo "----- scripts/make_fig8.py (md5 $(md5sum scripts/make_fig8.py | cut -d' ' -f1)), first 60 lines"
  head -60 scripts/make_fig8.py
fi
echo; echo "done: rule $MODE cube, evaluation, Table 5 and CIs. Send $LOG."
