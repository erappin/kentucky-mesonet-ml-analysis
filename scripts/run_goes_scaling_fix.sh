#!/usr/bin/env bash
# run_goes_scaling_fix.sh - Paper B: score the satellite arm with the GOES input scaling it was trained with.
# One unattended job: about 11 h for rule MN, about 25 h with the rule B rerun (the default).
#
# The finding. TileDataset standardizes the two GOES inputs (swdn_proxy, log1p cod) with a mean and standard
# deviation computed from 48 hours of covariate_goes.zarr each time it is built; the checkpoint never stored
# them. Training used the v1 cube. The rule MN and rule B evaluations rebuilt them from the fixed cubes, so
# every satellite input, GOES-16 hours included, was scaled differently from training. This job puts the
# training scaling back and re-scores.
#
# Stages
#   0  preflight: md5 pins; the cube holds rule MN; the canonical satellite dump is the rule MN dump;
#      nothing else is evaluating or training
#   1  rebuild the training scaling (scripts/goes_scaling.py rebuild, with self-checks)
#      -> checkpoints/unet_solar_radiation_goes.input_scaling.json
#   2  patch the evaluator to apply it (scripts/patch_goes_scaling.py)
#   3  gate, about 25 min: one GOES-16 week (10-17 Mar 2025), satellite and baseline arms, against the August
#      dumps. The satellite arm must reproduce the August bug run, whose scaling matched training. On failure
#      the patch is reverted and the sidecar set aside, so the server is as before.
#   4  rule MN with the training scaling, about 9.5 h: satellite-arm evaluation, Table 5, bootstrap CIs.
#      Rule MN as first scored is kept under *_ruleMNrecomp names.
#   5  reports: check_mn_run.py, make_fig8_v2.py, goes_scaling.py compare
#   6  rule B with the training scaling, about 13.5 h: run_robust_ruleB.sh (rule B cube, evaluation,
#      comparison with rule MN, cube back to rule MN). Rule B as first scored is kept under *_ruleBrecomp.
#
# From the repo root:
#   bash scripts/run_goes_scaling_fix.sh              launches in tmux session goes_scaling
#   options: --here (no tmux)  --no-ruleB (stop after stage 5)
#            --resume (after a stop in stage 4 or later: skip stages 1-3, which must have passed)
set -euo pipefail
SELF="$(readlink -f "$0")"
export REPO="${REPO:-$HOME/mesonet_interpolation}"
export PY="${PY:-python}"
SESSION="goes_scaling"
MN_MD5="${MN_MD5:-e4830de23fd869a77714275d6b7328b4}"      # rule MN satellite dump as first scored (1 Dec)
CKPT=checkpoints/unet_solar_radiation_goes.pt
CKPT_MD5="${CKPT_MD5:-beed0b4262e03a1b485cb34e098a8cf9}"
declare -A WANT=(
  [scripts/goes_scaling.py]=ac69586469e29c3e5afea7ee0f459638
  [scripts/patch_goes_scaling.py]=d47443c1249eb2ac03a74051d5040bd2
  [scripts/run_robust_ruleB.sh]=4e327b502435b344a91aa9705abe706e
  [scripts/robust_rules.py]=73faddd0697dc70530c87f90093e5718
  [scripts/run_fix_goes19.sh]=eaa2e80278923645d3cdedaf354d93fd
  [scripts/run_solar_ab_eval.sh]=a75d7bce7c7b170948ebbcdf4b1db287
  [scripts/make_table5.py]=6c222ba9c81a9834f11b1a234b0c249a
  [scripts/partb_open_items.py]=dd2ada1eb759eccab9612c48d3af51bd
  [scripts/check_mn_run.py]=c11c7dab2e1dada1db34c0cd38d7558b
  [scripts/make_fig8_v2.py]=b9927bfae92cac82ec596ee0455e9358
  [scripts/check_goes19_cod.py]=0eef4601f66fd3310db6a75d55a07d27
  [scripts/ingest_goes.py]=4ef18d79d2d1d58a2cbf87b53f385db0
  [scripts/ingest_goes_v2.py]=21e4a85414f3801e3564edc679431451
  [scripts/build_solar_proxy.py]=9906b7f40b99a515525c62916cee582a
  [src/data/tile_dataset.py]=2675870b409b742f2533e4e2b7e4dd52
)

HERE=0; RULEB=1; RESUME=0
for a in "$@"; do
  case "$a" in
    --here) HERE=1;; --no-ruleB) RULEB=0;; --resume) RESUME=1;;
    *) echo "usage: bash scripts/run_goes_scaling_fix.sh [--here] [--no-ruleB] [--resume]"; exit 2;;
  esac
done
if [[ $HERE -eq 0 && -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"; exit 1
  fi
  tmux new-session -d -s "$SESSION" "bash '$SELF' --here $*; echo; echo '[finished] press Enter to close'; read"
  echo "launched in tmux session '$SESSION' (about $([[ $RULEB -eq 1 ]] && echo 25 || echo 11) h)."
  echo "Watch: tmux attach -t $SESSION  (detach: Ctrl-b then d)"
  exit 0
fi

cd "$REPO"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate mesonet-interp; set -u
else
  echo "[warn] conda.sh not found; using $(command -v "$PY")"
fi
mkdir -p outputs/logs results_partb/goes_scaling
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="outputs/logs/goes_scaling_${TS}.log"
exec > >(tee -a "$LOG") 2>&1
T0=$(date +%s)
banner() { echo; echo "==================== $1 ==================== ($(date -u +%H:%M) UTC)"; }
md5() { md5sum "$1" | cut -d' ' -f1; }
STAGE=0
SIDE_NEW=0
undo() {      # a stop in stages 1-3 leaves the server as it was: evaluator and training script restored, sidecar set aside
  [[ $STAGE -ge 1 && $STAGE -le 3 ]] || return 0
  echo "undoing stages 1-${STAGE}:"
  if [[ $STAGE -ge 2 ]]; then
    "$PY" scripts/patch_goes_scaling.py --revert || echo "  [warn] revert reported a problem; check: python scripts/patch_goes_scaling.py --check"
  fi
  if [[ $SIDE_NEW -eq 1 && -f "$SIDE" ]]; then mv "$SIDE" "${SIDE%.json}.rejected_${TS}.json"; echo "  set aside $SIDE"; fi
  SIDE_NEW=0
}
hint() { [[ $STAGE -ge 4 ]] && echo "stages 1-3 passed; after fixing the cause, continue with: bash scripts/run_goes_scaling_fix.sh --resume$([[ $RULEB -eq 0 ]] && echo ' --no-ruleB')"; true; }
fatal() { echo "FATAL: $*"; undo; hint; echo "log: $LOG"; exit 1; }
trap 'echo "STOPPED in stage $STAGE (line $LINENO)"; undo; hint' ERR
echo "ARGV: $SELF $*"
echo "host: $(hostname)  utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)  repo: $REPO  log: $LOG"

STEM=outputs/reports/preds_solar_radiation_2025-01-01_2026-01-01
PQ="${STEM}_goes.parquet"
T5=results_partb/solar_ab
OI=results_partb/open_items
SIDE="${CKPT%.pt}.input_scaling.json"
# the same list run_robust_ruleB.sh tags per rule
RULEFILES=("$PQ" "$T5/table5.csv" "$T5/table5_stations.csv" "$OI/table5_fullprec_bootstrap.csv"
           "$OI/cod_seam_2024_vs_2025.csv" "$OI/cod_seam_allhours.csv" "outputs/logs/solar_ab/eval_goes.log"
           "outputs/reports/loo_solar_radiation_2025-01-01_2026-01-01_goes.json")
tagged() { local f="$1" r="$2"; echo "${f%.*}_rule${r}.${f##*.}"; }
keep_as() {   # copy a file to its _rule<r> name; an existing copy must be identical
  local f="$1" r="$2" dst; dst="$(tagged "$f" "$r")"
  if [[ ! -f "$f" ]]; then echo "  absent   $f"
  elif [[ -f "$dst" ]]; then cmp -s "$f" "$dst" || fatal "$dst exists and differs from $f"; echo "  kept     $dst"
  else cp -p "$f" "$dst"; echo "  saved    $dst"; fi
}
keep_dir() {  # copy a directory to <dir>_recomp once
  local d="$1"
  if [[ -d "$d" && ! -e "${d}_recomp" ]]; then cp -rp "$d" "${d}_recomp"; echo "  saved    ${d}_recomp/"
  elif [[ -e "${d}_recomp" ]]; then echo "  kept     ${d}_recomp/"; fi
}
rule_now() { "$PY" scripts/robust_rules.py state | tail -1; }
evaluating() { pgrep -f '^[^ ]*(python[0-9.]*|torchrun)( [^ ]+)* [^ ]*(evaluate_leave_station_out|train_unet_ddp)\.py' >/dev/null; }

STAGE=0; banner "0. preflight"
for f in "${!WANT[@]}"; do
  [[ -f "$f" ]] || fatal "missing $f"
  [[ "$(md5 "$f")" == "${WANT[$f]}" ]] || fatal "$f md5 $(md5 "$f"), expected ${WANT[$f]}"
  echo "md5 ok  $f"
done
[[ -f "$CKPT" && "$(md5 "$CKPT")" == "$CKPT_MD5" ]] || fatal "$CKPT is not the trained satellite arm (md5 $CKPT_MD5)"
echo "md5 ok  $CKPT"
if [[ $RESUME -eq 0 ]]; then "$PY" scripts/patch_goes_scaling.py --check --expect original || fatal "the evaluator, training script or src/data/input_scaling.py is not in its original state"
else "$PY" scripts/patch_goes_scaling.py --check --expect patched || fatal "--resume: the patch from stage 2 is not in place"; fi
for s in robust_ruleB fix_goes19 solar_ab_eval; do
  tmux has-session -t "$s" 2>/dev/null && fatal "tmux session '$s' is open; run this after it finishes"
done
evaluating && fatal "an evaluation or training process is running"
# run_solar_ab_eval.sh refuses to start if any command line names the evaluator or the training script
# (an editor or pager open on them counts); check now rather than after the gate
if pgrep -af "evaluate_leave_station_out.py|train_unet_ddp.py" | grep -v -E "^$$ " >/dev/null; then
  pgrep -af "evaluate_leave_station_out.py|train_unet_ddp.py" || true
  fatal "close the process(es) above first (run_solar_ab_eval.sh would refuse to run in stage 4)"
fi
"$PY" scripts/robust_rules.py state
[[ "$(rule_now)" == "rule=MN" ]] || fatal "the cube does not hold rule MN"
[[ -f "${STEM}_goes_dqfbug.parquet" && -f "${STEM}_goesbase.parquet" ]] || fatal "the August dumps (_dqfbug, _goesbase) are missing"
if [[ $RESUME -eq 0 ]]; then
  [[ -f "$PQ" && "$(md5 "$PQ")" == "$MN_MD5" ]] || fatal "$PQ is not the rule MN dump as first scored (md5 $MN_MD5)"
  [[ "$(md5 "$(tagged "$PQ" MN)")" == "$MN_MD5" ]] || fatal "$(tagged "$PQ" MN) is not the rule MN dump"
  [[ ! -e "$SIDE" ]] || fatal "$SIDE already exists; this looks like a second run (use --resume, or move it aside)"
  echo "state: rule MN cube, rule MN dump as first scored (md5 $MN_MD5)"
else
  [[ "$(md5 "$(tagged "$PQ" MNrecomp)")" == "$MN_MD5" ]] || fatal "--resume: $(tagged "$PQ" MNrecomp) is not the first rule MN dump"
  [[ -f "$SIDE" ]] || fatal "--resume: $SIDE missing; stages 1-3 did not finish, start without --resume"
  "$PY" -c "import json,sys; v=json.load(open('results_partb/goes_scaling/gate.json'))['verdict']; sys.exit(v not in ('EXACT','NEAR'))" \
    || fatal "--resume: the stage 3 gate did not pass"
  echo "state: resuming at stage 4 (sidecar present, gate passed)"
fi
df -h . | tail -1 | awk '{print "disk: " $4 " free on " $6}'
if command -v nvidia-smi >/dev/null; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
  [[ -n "$busy" ]] && { echo "[warn] GPU processes already running:"; echo "$busy"; } || echo "GPU: no other compute processes"
fi
echo "cube sizes the HRRR and GOES scalings were computed from, by log (HRRR unchanged = its scaling unchanged):"
grep -rhoE "(HRRR|GOES) covariates enabled: .*[0-9]+ hours in cube" outputs/logs 2>/dev/null \
  | sed -E 's/enabled: .*, ([0-9]+) hours/enabled: \1 hours/; s/ \+ validity//' | sort | uniq -c || true

if [[ $RESUME -eq 0 ]]; then
  STAGE=1; banner "1. rebuild the training-time GOES scaling"
  "$PY" -u scripts/goes_scaling.py rebuild || fatal "rebuild stopped; nothing was changed"
  SIDE_NEW=1

  STAGE=2; banner "2. patch the evaluator"
  "$PY" -u scripts/patch_goes_scaling.py || fatal "patch stopped"

  STAGE=3; banner "3. gate: one GOES-16 week, against the August runs"
  GS=2025-03-10; GE=2025-03-17
  for arm in goes goesbase; do
    tag="scalegate_${arm}_${TS}"
    echo "--- $arm arm ($tag)"
    "$PY" -u scripts/evaluate_leave_station_out.py --variable solar_radiation --start "$GS" --end "$GE" \
        --checkpoint "checkpoints/unet_solar_radiation_${arm}.pt" --report-tag "$tag" --dump-predictions 2>&1 \
      | tee "outputs/logs/goes_scaling_gate_${arm}_${TS}.log" | grep -v -E "^\S+ \S+ INFO:   [0-9]+/[0-9]+ hours" || true
    [[ -s "outputs/reports/preds_solar_radiation_${GS}_${GE}_${tag}.parquet" ]] || fatal "the $arm gate run wrote no dump"
  done
  grep -q "GOES input scaling fixed at training time" "outputs/logs/goes_scaling_gate_goes_${TS}.log" \
    || fatal "the satellite gate run did not report the training scaling"
  set +e
  "$PY" -u scripts/goes_scaling.py gate --start "$GS" --end "$GE" --sat-tag "scalegate_goes_${TS}" \
      --base-tag "scalegate_goesbase_${TS}" --mn "$(tagged "$PQ" MN)"
  RCG=$?
  set -e
  [[ $RCG -eq 0 ]] || fatal "gate failed; the patch is reverted and the sidecar set aside, so the server is as before"
  SIDE_NEW=0
fi

STAGE=4; banner "4. rule MN with the training scaling: satellite arm, full year"
if [[ $RESUME -eq 0 ]]; then
  echo "keeping rule MN as first scored:"
  for f in "${RULEFILES[@]}"; do keep_as "$f" MNrecomp; done
  keep_dir results_partb/mn_check
  keep_dir results_partb/robust_ruleB
  for f in figures/fig8_solar_ab_v2.pdf figures/fig8_solar_ab_v2.png; do
    g="${f%.*}_recomp.${f##*.}"
    if [[ -f "$f" && ! -f "$g" ]]; then cp -p "$f" "$g"; echo "  saved    $g"; fi
  done
else
  echo "rule MN as first scored was kept by the earlier attempt (*_ruleMNrecomp)"
fi
echo "setting rule B as first scored aside:"
for f in "${RULEFILES[@]}"; do
  b="$(tagged "$f" B)"; bb="$(tagged "$f" Brecomp)"
  if [[ -f "$b" ]]; then
    if [[ -f "$bb" ]]; then cmp -s "$b" "$bb" || fatal "$bb exists and differs from $b"; rm -f "$b"
    else mv "$b" "$bb"; fi
    echo "  moved    $b -> $bb"
  fi
done
if [[ -f "$PQ" ]]; then
  if cmp -s "$PQ" "$(tagged "$PQ" MNrecomp)"; then rm -f "$PQ"; echo "removed $PQ (kept as $(tagged "$PQ" MNrecomp))"
  else mv "$PQ" "${PQ%.parquet}_prev_${TS}.parquet"; echo "moved a partial earlier dump aside: ${PQ%.parquet}_prev_${TS}.parquet"; fi
fi
echo "baseline arm dump is reused (its GOES channels are zeroed, so the scaling does not reach it)"
TMUX="${TMUX:-inline}" bash scripts/run_solar_ab_eval.sh || fatal "the full-year evaluation stopped (see above)"
[[ -s "$PQ" ]] || fatal "no new satellite-arm dump at $PQ"
grep -q "GOES input scaling fixed at training time" outputs/logs/solar_ab/eval_goes.log \
  || fatal "the evaluation log does not show the training scaling"
grep "input scaling" outputs/logs/solar_ab/eval_goes.log | sed 's/^/  /'
"$PY" -u scripts/partb_open_items.py table5
NEW_MD5="$(md5 "$PQ")"
echo "rule MN with the training scaling: dump md5 $NEW_MD5"
echo "these become the rule MN outputs (_ruleMN):"
for f in "${RULEFILES[@]}"; do
  [[ -f "$f" ]] && cp -p "$f" "$(tagged "$f" MN)" && echo "  updated  $(tagged "$f" MN)"
done

STAGE=5; banner "5. reports"
"$PY" -u scripts/goes_scaling.py compare || echo "[warn] goes_scaling.py compare failed (the run continues)"
"$PY" -u scripts/check_mn_run.py 2>&1 | tee "outputs/logs/check_mn_run_${TS}.log" \
  || echo "[warn] check_mn_run.py failed (the run continues)"
"$PY" -u scripts/make_fig8_v2.py 2>&1 | tee "outputs/logs/fig8_v2_${TS}.log" \
  || echo "[warn] make_fig8_v2.py failed (the run continues)"

VERDICT_B="not run (--no-ruleB)"
if [[ $RULEB -eq 1 ]]; then
  STAGE=6; banner "6. rule B with the training scaling (run_robust_ruleB.sh)"
  if [[ -d results_partb/robust_ruleB && -d results_partb/robust_ruleB_recomp ]]; then
    rm -rf results_partb/robust_ruleB; echo "cleared results_partb/robust_ruleB (first-scored copy in robust_ruleB_recomp/)"
  fi
  set +e
  MN_MD5="$NEW_MD5" bash scripts/run_robust_ruleB.sh --here --skip-mn-checks
  RCB=$?
  set -e
  if [[ -f results_partb/robust_ruleB/verdict.json ]]; then
    VERDICT_B="$("$PY" -c "import json; print(json.load(open('results_partb/robust_ruleB/verdict.json'))['verdict'])")"
  else
    VERDICT_B="no verdict (run_robust_ruleB.sh status $RCB; see its log above)"
  fi
fi

STAGE=7; banner "summary"
"$PY" -c "import json; print('gate:              ' + json.load(open('results_partb/goes_scaling/gate.json'))['verdict'])" || true
echo "sidecar:           $SIDE (md5 $(md5 "$SIDE"))"
echo "rule MN dump:      $PQ (md5 $(md5 "$PQ"))   first scored: $(tagged "$PQ" MNrecomp)"
echo "rule B verdict:    $VERDICT_B"
echo "cube now:          $(rule_now)"
echo "elapsed:           $(( ($(date +%s) - T0) / 3600 )) h $(( ( ($(date +%s) - T0) % 3600) / 60 )) min"
echo "done. Send $LOG and figures/fig8_solar_ab_v2.png"
