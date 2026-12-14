#!/usr/bin/env bash
# run_robust_ruleB.sh - Paper B section 5d robustness run, as one unattended job (about 14 h).
#
# Does the GOES-19-era solar benefit survive a stricter cloud filter? Rule MN (the paper's run) keeps 94%
# of GOES-19 cloudy pixels; GOES-16's good-quality code kept 37% in the training year; rule B keeps 22%.
# The decision rule is fixed in scripts/robust_rules.py before the run.
#
# Stages
#   0  preflight: md5 pins; the cube holds rule MN; the canonical dump is the rule MN dump (md5); tag the
#      rule MN outputs that run_fix_goes19.sh does not tag (per-station table, seam CSVs, eval log, LOO json)
#   1  on the rule MN state, before anything changes: check_mn_run.py and make_fig8_v2.py
#   2  snapshot six GOES-19 hours of the rule MN cube
#   3  rule B: bash scripts/run_fix_goes19.sh B --here  (gate, cube, proxy, evaluation, Table 5, CIs)
#   4  compare rule MN with rule B on the same station-hours (robust_rules.py compare): the verdict
#   5  put the server back to rule MN: rebuild the cube with rule MN (no evaluation), check it is
#      byte-identical to the stage 2 snapshot, and copy the _ruleMN outputs back to the canonical names
# Rule B's outputs stay under *_ruleB names and results_partb/robust_ruleB/.
#
# From the repo root:
#   bash scripts/run_robust_ruleB.sh                    launches in tmux session robust_ruleB
#   options: --here (no tmux)  --skip-mn-checks (stage 1 already done)  --no-restore (leave the cube on rule B)
set -euo pipefail
SELF="$(readlink -f "$0")"
export REPO="${REPO:-$HOME/mesonet_interpolation}"
export PY="${PY:-python}"
SESSION="robust_ruleB"
MN_MD5="${MN_MD5:-e4830de23fd869a77714275d6b7328b4}"   # rule MN satellite-arm dump, from the MN run log
declare -A WANT=(
  [scripts/run_fix_goes19.sh]=eaa2e80278923645d3cdedaf354d93fd
  [scripts/robust_rules.py]=73faddd0697dc70530c87f90093e5718
  [scripts/check_mn_run.py]=c11c7dab2e1dada1db34c0cd38d7558b
  [scripts/make_fig8_v2.py]=b9927bfae92cac82ec596ee0455e9358
  [scripts/partb_open_items.py]=dd2ada1eb759eccab9612c48d3af51bd
)

HERE=0; MNCHK=1; RESTORE=1
for a in "$@"; do
  case "$a" in
    --here) HERE=1;; --skip-mn-checks) MNCHK=0;; --no-restore) RESTORE=0;;
    *) echo "usage: bash scripts/run_robust_ruleB.sh [--here] [--skip-mn-checks] [--no-restore]"; exit 2;;
  esac
done
if [[ $HERE -eq 0 && -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"; exit 1
  fi
  tmux new-session -d -s "$SESSION" "bash '$SELF' --here $*; echo; echo '[finished] press Enter to close'; read"
  echo "launched in tmux session '$SESSION' (about 14 h). Watch: tmux attach -t $SESSION  (detach: Ctrl-b then d)"
  exit 0
fi

cd "$REPO"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate mesonet-interp; set -u
else
  echo "[warn] conda.sh not found; using $(command -v "$PY")"
fi
mkdir -p outputs/logs
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="outputs/logs/robust_ruleB_${TS}.log"
exec > >(tee -a "$LOG") 2>&1
T0=$(date +%s)
banner() { echo; echo "==================== $1 ==================== ($(date -u +%H:%M) UTC)"; }
md5() { md5sum "$1" | cut -d' ' -f1; }
fatal() { echo "FATAL: $*"; exit 1; }
echo "ARGV: $SELF $*"
echo "host: $(hostname)  utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)  repo: $REPO  log: $LOG"

STEM=outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01
PQ="${STEM}_goes.parquet"
T5=results_partb/solar_ab
OI=results_partb/open_items
# files with a rule-specific version; run_fix_goes19.sh tags only the dump, table5.csv and the bootstrap CSV
RULEFILES=("$PQ" "$T5/table5.csv" "$T5/table5_stations.csv" "$OI/table5_fullprec_bootstrap.csv"
           "$OI/cod_seam_2024_vs_2025.csv" "$OI/cod_seam_allhours.csv" "outputs/logs/solar_ab/eval_goes.log"
           "outputs/reports/loo_solar_radiation_2025-01-01_2026-01-01_goes.json")
tagged() { local f="$1" r="$2"; echo "${f%.*}_rule${r}.${f##*.}"; }
tag() {   # copy a canonical file to its _rule<r> name; never overwrite
  local f="$1" r="$2" dst; dst="$(tagged "$f" "$r")"
  if [[ ! -f "$f" ]]; then echo "  absent   $f"
  elif [[ -f "$dst" ]]; then
    if cmp -s "$f" "$dst"; then echo "  kept     $dst (identical)"; else echo "  kept     $dst (differs from $f; left as is)"; fi
  else cp -p "$f" "$dst"; echo "  tagged   $dst"; fi
}
rule_now() { "$PY" scripts/robust_rules.py state | tail -1; }

banner "0. preflight"
for f in "${!WANT[@]}"; do
  [[ -f "$f" ]] || fatal "missing $f"
  [[ "$(md5 "$f")" == "${WANT[$f]}" ]] || fatal "$f md5 $(md5 "$f"), expected ${WANT[$f]}"
  echo "md5 ok  $f"
done
"$PY" scripts/robust_rules.py state
[[ "$(rule_now)" == "rule=MN" ]] || fatal "the cube does not hold rule MN; this job starts from the rule MN state"
[[ -f "$PQ" && "$(md5 "$PQ")" == "$MN_MD5" ]] || fatal "$PQ is not the rule MN dump (md5 $MN_MD5)"
[[ -f "$(tagged "$PQ" MN)" && "$(md5 "$(tagged "$PQ" MN)")" == "$MN_MD5" ]] || fatal "$(tagged "$PQ" MN) missing or not the MN dump"
cmp -s "$T5/table5.csv" "$T5/table5_ruleMN.csv" || fatal "$T5/table5.csv is not the rule MN table"
echo "the server holds the rule MN state (cube rule log, dump md5 $MN_MD5, Table 5)"
echo "tagging rule MN outputs:"
for f in "${RULEFILES[@]}"; do tag "$f" MN; done
echo; df -h . | tail -1 | awk '{print "disk: " $4 " free on " $6}'
if command -v nvidia-smi >/dev/null; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
  if [[ -n "$busy" ]]; then echo "[warn] GPU processes already running (the evaluation will share the GPU):"; echo "$busy"
  else echo "GPU: no other compute processes"; fi
fi
echo "plan: MN checks ~0.5 h, rule B cube ~2 h, rule B evaluation ~9.5 h, comparison ~10 min, rule MN cube restore ~2 h"

if [[ $MNCHK -eq 1 ]]; then
  banner "1. checks on the rule MN state (before anything changes)"
  "$PY" -u scripts/check_mn_run.py 2>&1 | tee "outputs/logs/check_mn_run_${TS}.log" \
    || echo "[warn] check_mn_run.py failed; see outputs/logs/check_mn_run_${TS}.log (the run continues)"
  "$PY" -u scripts/make_fig8_v2.py 2>&1 | tee "outputs/logs/fig8_v2_${TS}.log" \
    || echo "[warn] make_fig8_v2.py failed (the run continues)"
else
  banner "1. checks on the rule MN state: skipped (--skip-mn-checks)"
fi

banner "2. snapshot of the rule MN cube"
SNAP="outputs/logs/robust_ruleB_mn_snapshot_${TS}.npz"
"$PY" -u scripts/robust_rules.py snapshot --out "$SNAP"

banner "3. rule B: cube, proxy, evaluation, Table 5 (run_fix_goes19.sh B)"
set +e
bash scripts/run_fix_goes19.sh B --here
RC=$?
set -e
echo "run_fix_goes19.sh B exit status: $RC"

VERDICT="not reached"
if [[ $RC -eq 0 ]]; then
  banner "4. rule MN against rule B"
  echo "tagging rule B outputs:"
  for f in "${RULEFILES[@]}"; do tag "$f" B; done
  if "$PY" -u scripts/robust_rules.py compare; then
    VERDICT="$("$PY" -c "import json; print(json.load(open('results_partb/robust_ruleB/verdict.json'))['verdict'])")"
  else
    echo "[warn] comparison failed; the rule B outputs are kept under *_ruleB names"; VERDICT="comparison failed"
  fi
else
  echo "[warn] the rule B run stopped (status $RC); no comparison. Its log is the latest outputs/logs/fix_goes19_B_*.log"
fi

RESTORED="not attempted (--no-restore)"
if [[ $RESTORE -eq 1 ]]; then
  banner "5. back to rule MN"
  if [[ "$(rule_now)" == "rule=MN" ]] && "$PY" scripts/robust_rules.py verify --snap "$SNAP"; then
    echo "the cube never left rule MN; no rebuild needed"
  else
    set +e
    bash scripts/run_fix_goes19.sh MN --here --no-eval
    RC2=$?
    set -e
    [[ $RC2 -eq 0 ]] || fatal "the rule MN rebuild stopped (status $RC2); the cube is NOT back on rule MN. Rerun: bash scripts/run_fix_goes19.sh MN --no-eval"
    "$PY" -u scripts/robust_rules.py verify --snap "$SNAP" \
      || fatal "the rebuilt cube differs from the rule MN snapshot $SNAP"
  fi
  echo "restoring the canonical outputs from their _ruleMN copies:"
  if [[ -f "$PQ" && ! -f "$(tagged "$PQ" B)" && "$(md5 "$PQ")" != "$MN_MD5" ]]; then
    fatal "$PQ is neither the rule MN dump nor tagged as rule B; left untouched for inspection"
  fi
  for f in "${RULEFILES[@]}"; do
    src="$(tagged "$f" MN)"
    if [[ -f "$src" ]]; then cp -p "$src" "$f"; echo "  restored $f"; fi
  done
  [[ "$(md5 "$PQ")" == "$MN_MD5" ]] || fatal "$PQ md5 after restore is not the rule MN dump"
  for f in "${STEM}"_goes_prev_*.parquet; do
    [[ -f "$f" ]] || continue
    if cmp -s "$f" "$(tagged "$PQ" MN)"; then rm -f "$f"; echo "  removed $f (a duplicate of the _ruleMN dump that run_fix_goes19.sh moved aside)"; fi
  done
  echo "$(rule_now) in the cube; canonical dump md5 $(md5 "$PQ")"
  RESTORED="yes: cube byte-identical to the rule MN snapshot, canonical outputs = rule MN"
fi

banner "summary"
echo "rule B run status: $RC"
echo "verdict:           $VERDICT   (results_partb/robust_ruleB/compare_MN_vs_B.csv)"
echo "back to rule MN:   $RESTORED"
echo "elapsed:           $(( ($(date +%s) - T0) / 3600 )) h $(( ( ($(date +%s) - T0) % 3600) / 60 )) min"
echo "done. Send $LOG"
[[ $RC -eq 0 ]]
