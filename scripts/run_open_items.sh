#!/usr/bin/env bash
# run_open_items.sh - Paper B open items from the r4 review. Read-only analyses;
# all outputs go to results_partb/open_items/, the log to outputs/logs/.
#
# From the repo root:
#   bash scripts/run_open_items.sh                 all steps, in a tmux session
#   bash scripts/run_open_items.sh table5 gaps     only these steps, in tmux
#   bash scripts/run_open_items.sh --here table5   in this shell, no tmux
#
# Steps, cheapest first: width90 table5 feed ckpt cod2024 gaps
# A failed step is reported and the rest still run.
set -euo pipefail
SELF="$(readlink -f "$0")"
REPO="${REPO:-$HOME/mesonet_interpolation}"
PY="${PY:-python}"
PY_MD5="dd2ada1eb759eccab9612c48d3af51bd"
SESSION="partb_open_items"

if [[ "${1:-}" != "--here" ]]; then
  if [[ -n "${TMUX:-}" ]]; then exec bash "$SELF" --here "$@"; fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach: tmux attach -t $SESSION"; exit 1
  fi
  tmux new-session -d -s "$SESSION" "bash '$SELF' --here $*; echo; echo '[finished] press Enter to close'; read"
  echo "launched in tmux session '$SESSION'. Watch: tmux attach -t $SESSION  (detach: Ctrl-b then d)"
  exit 0
fi
shift

cd "$REPO"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"; set +u; conda activate mesonet-interp; set -u
else
  echo "[warn] conda.sh not found; using $(command -v "$PY")"
fi
mkdir -p outputs/logs results_partb/open_items
LOG="outputs/logs/open_items_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG") 2>&1
echo "ARGV: $SELF $*"
echo "host: $(hostname)  utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)  repo: $REPO  log: $LOG"

got="$(md5sum scripts/partb_open_items.py | cut -d' ' -f1)"
if [[ "$got" != "$PY_MD5" ]]; then
  echo "FATAL: scripts/partb_open_items.py md5 is $got, expected $PY_MD5 (stale or edited copy)"; exit 1
fi
echo "scripts/partb_open_items.py md5 ok ($got)"

STEPS=("$@")
if [[ ${#STEPS[@]} -eq 0 ]]; then STEPS=(width90 table5 feed ckpt cod2024 gaps); fi
failed=()
for s in "${STEPS[@]}"; do
  echo; echo "==================== $s ===================="
  t0=$(date +%s)
  if "$PY" -u scripts/partb_open_items.py "$s"; then
    echo "== $s OK ($(( $(date +%s) - t0 )) s)"
  else
    echo "== $s FAILED (see the FATAL line above)"; failed+=("$s")
  fi
done
echo
echo "outputs in results_partb/open_items/:"
ls -l results_partb/open_items/
echo "failed steps: ${failed[*]:-none}"
echo "log: $LOG"
