#!/usr/bin/env bash
# Fetch HRRR covariates for 2025 (the TEST year). Without this, the test-year
# HRRR evaluations cannot run. Resumable, detached tmux, appends to the existing
# store (which holds 2021-2024). CPU/network only -> runs fine alongside GPU
# training or the 2021-2022 fetch.
#
# Usage:
#   bash scripts/run_fetch_2025.sh              # launch detached
#   tmux attach -t hrrrfetch2025                # watch (Ctrl-b then d)
#   bash scripts/run_fetch_2025.sh --verify-only

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/package_config.sh"

SESSION="hrrrfetch2025"
START="2025-01-01"; END="2026-01-01"
LOG="$LOG_DIR/fetch_hrrr_2025.log"

cd "$ROOT"

if [[ "${1:-}" == "--verify-only" ]]; then
  echo "HRRR coverage for 2025 (test year):"
  if hrrr_coverage "$START" "$END"; then echo "  COMPLETE."; else echo "  incomplete."; fi
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach: tmux attach -t $SESSION"
  hrrr_coverage "$START" "$END" || true
  exit 1
fi

echo "Pre-run coverage:"; hrrr_coverage "$START" "$END" || true
echo "Starting resumable 2025 fetch in tmux session '$SESSION' ..."

read -r -d '' CMD <<EOF || true
set -e
cd "$ROOT"
echo "==== HRRR 2025 FETCH START \$(date) ===="
$PY scripts/fetch_hrrr.py --start $START --end $END 2>&1 | tee -a "$LOG"
echo "==== HRRR 2025 FETCH FINISHED \$(date) ===="
bash "$HERE/run_fetch_2025.sh" --verify-only
EOF

tmux new-session -d -s "$SESSION" "$CMD; echo; echo '(fetch finished - press enter to close)'; read"

echo "Launched. Commands:"
echo "  watch:    tmux attach -t $SESSION       (detach: Ctrl-b then d)"
echo "  tail:     tail -f $LOG"
echo "  coverage: bash scripts/run_fetch_2025.sh --verify-only"
echo "  kill:     tmux kill-session -t $SESSION"
echo ""
echo "Independent of GPU work; needed before the 2025 test-year HRRR evals."
