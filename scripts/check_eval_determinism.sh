#!/usr/bin/env bash
# check_eval_determinism.sh - is the solar LOO evaluation repeatable? About 25 min on the GPU.
#
# Why: between the bug run and the rule MN run, the satellite arm's predictions on GOES-16 hours changed
# (62% of station-hours, mean |diff| about 2 W m-2 by day) although those hours of the cube are byte-identical.
# Two explanations: (1) run-to-run GPU nondeterminism, or (2) GOES-16-hour predictions depend on GOES-19
# hours, for example through normalization statistics computed over the whole cube.
#
# Test: evaluate the satellite arm twice on one GOES-16 week (10-17 March 2025, the month with the largest
# differences) with nothing changed in between, and compare the two runs with each other, with the rule MN
# dump, and with the bug-run dump. It also prints the evaluator's GOES-handling code into the log.
# Read-only for every existing file; writes two small dumps tagged det1_/det2_<time>.
#
# Run from the repo root when the cube holds rule MN and nothing else uses the GPU (not during
# run_robust_ruleB.sh; the script refuses):
#     bash scripts/check_eval_determinism.sh
set -euo pipefail
REPO="${REPO:-$HOME/mesonet_interpolation}"
PY="${PY:-python}"
S="${DET_START:-2025-03-10}"
E="${DET_END:-2025-03-17}"
cd "$REPO"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate mesonet-interp; set -u
fi
mkdir -p outputs/logs
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="outputs/logs/eval_determinism_${TS}.log"
exec > >(tee -a "$LOG") 2>&1
echo "ARGV: $0 $*   host: $(hostname)  utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)  window $S..$E  log: $LOG"

# guards: same cube for both runs, GPU to ourselves
for s in robust_ruleB fix_goes19 solar_ab_eval; do
  if tmux has-session -t "$s" 2>/dev/null; then echo "STOP: tmux session '$s' is open; run this after it finishes"; exit 1; fi
done
if pgrep -f '^[^ ]*(python[0-9.]*|torchrun)( [^ ]+)* [^ ]*(evaluate_leave_station_out|train_unet_ddp)\.py' >/dev/null; then
  echo "STOP: an evaluation or training process is running"; exit 1
fi
STATE="$("$PY" scripts/robust_rules.py state | tail -1)"
[[ "$STATE" == "rule=MN" ]] || { echo "STOP: the cube holds $STATE, not rule MN"; exit 1; }
echo "cube: $STATE; no other evaluation running"
for f in scripts/evaluate_leave_station_out.py scripts/patch_eval_loo_goes.py checkpoints/unet_solar_radiation_goes.pt; do
  echo "md5 $(md5sum "$f" | cut -d' ' -f1)  $f"
done

echo; echo "==================== the evaluator's GOES handling (for reading, not run) ===================="
echo "----- scripts/patch_eval_loo_goes.py (whole file)"
cat -n scripts/patch_eval_loo_goes.py
echo "----- scripts/evaluate_leave_station_out.py: lines touching GOES, normalization or determinism (+-4 lines)"
grep -n -i -E -C4 "goes|swdn|proxy|cod|norm|_mean|_std|stats|deterministic|benchmark|autocast|bfloat16|float16|amp\b|seed" \
  scripts/evaluate_leave_station_out.py || echo "  (no matching lines)"

echo; echo "==================== two identical evaluations, $S..$E ===================="
for k in 1 2; do
  TAG="det${k}_${TS}"
  echo "--- run $k (tag $TAG)"
  "$PY" -u scripts/evaluate_leave_station_out.py --variable solar_radiation --start "$S" --end "$E" \
      --checkpoint checkpoints/unet_solar_radiation_goes.pt --report-tag "$TAG" --dump-predictions 2>&1 \
    | grep -v -E "^\S+ \S+ INFO:   [0-9]+/[0-9]+ hours" || true
  [[ -s "outputs/reports/preds_solar_radiation_${S}_${E}_${TAG}.parquet" ]] \
    || { echo "STOP: run $k wrote no dump"; exit 1; }
done

echo; echo "==================== comparison ===================="
"$PY" - "$S" "$E" "$TS" <<'EOF'
import sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl
sys.path.insert(0, "scripts")
import check_mn_run as C

S, E, TS = sys.argv[1:4]
rep = Path("outputs/reports")
lo, hi = int(pd.Timestamp(S, tz="UTC").value), int(pd.Timestamp(E, tz="UTC").value)
year = "preds_solar_radiation_2025-01-01_2026-01-01"
mn = rep / f"{year}_goes_ruleMN.parquet"
if not mn.exists():
    mn = rep / f"{year}_goes.parquet"
src = {"run 1": rep / f"preds_solar_radiation_{S}_{E}_det1_{TS}.parquet",
       "run 2": rep / f"preds_solar_radiation_{S}_{E}_det2_{TS}.parquet",
       "MN run": mn, "bug run": rep / f"{year}_goes_dqfbug.parquet"}
d = None
for k, p in src.items():
    x = C.load(p, k).filter((pl.col("t_ns") >= lo) & (pl.col("t_ns") < hi))
    d = x if d is None else d.join(x.drop("y_true"), on=["station_id", "t_ns"], how="inner")
d = d.filter(pl.all_horizontal(pl.col(["y_true"] + list(src)).is_finite()))
day = d["y_true"].to_numpy() > 1
print(f"station-hours in all four: {d.height:,} ({day.sum():,} daytime)")
if d.height < 1000 or day.sum() < 100:
    sys.exit("STOP: too few shared station-hours to compare; check the window and the dump names above")
stats = {}
print(f"{'pair':22s}{'identical':>11s}{'mean diff':>11s}{'sd':>8s}{'mean |diff| day':>17s}{'p99 |diff|':>12s}{'max':>9s}")
for a, b in (("run 1", "run 2"), ("MN run", "run 1"), ("MN run", "run 2"), ("bug run", "MN run")):
    x = (d[b] - d[a]).to_numpy()
    stats[(a, b)] = r = dict(same=float(np.mean(np.abs(x) < 1e-6)), mean=float(x.mean()), sd=float(x.std()),
                             day=float(np.abs(x[day]).mean()), p99=float(np.percentile(np.abs(x), 99)),
                             mx=float(np.abs(x).max()))
    print(f"{b + ' - ' + a:22s}{100 * r['same']:10.2f}%{r['mean']:+11.3f}{r['sd']:8.3f}{r['day']:17.3f}{r['p99']:12.3f}{r['mx']:9.2f}")
for k in src:
    print(f"  bias-free RMSE (per station) {k:8s} {C.bf_rmse(d, k):.4f} W m-2")
rep12, mn1, bug = stats[("run 1", "run 2")], stats[("MN run", "run 1")], stats[("bug run", "MN run")]
if rep12["same"] > 0.9999:
    if mn1["same"] > 0.9999:
        v = ("DETERMINISTIC, and today's evaluation reproduces the rule MN run exactly. The bug-run difference on "
             "these GOES-16 hours therefore came from the cube change: GOES-16-hour predictions depend on GOES-19 "
             "hours. Read the printed code for statistics computed over the whole cube.")
    else:
        v = ("DETERMINISTIC now, but today's runs differ from the rule MN run on the same hours: something changed "
             "since that run (cube or code). Stop and compare md5s before trusting either.")
elif rep12["sd"] >= 0.5 * bug["sd"]:
    v = (f"NOT DETERMINISTIC: two identical runs differ by sd {rep12['sd']:.2f} W m-2, comparable to the bug-run "
         f"versus MN difference (sd {bug['sd']:.2f}). The GOES-16-era shift is run-to-run noise of the GPU "
         "evaluation; the Table 5 numbers stand.")
else:
    v = (f"NOT DETERMINISTIC, but the repeat spread (sd {rep12['sd']:.2f}) is well below the bug-run versus MN "
         f"difference (sd {bug['sd']:.2f}): both noise and a real dependence on GOES-19 hours. Read the printed code.")
print(f"\nVERDICT: {v}")
EOF
echo; echo "done. Send $LOG"
