#!/usr/bin/env bash
# run_all_fields_parallel.sh
# ==========================
# Regenerate the seven non-precip analysis fields (seamless, overlap 96, stride 1)
# for both years, dispatching variables across the TWO A6000 GPUs so the run
# finishes in a fraction of the sequential wall clock.
#
# GPU scheduling: the U-Net inference is GPU-bound and a single overlap-96 job
# uses a good chunk of a 48 GB A6000. Running one job per GPU (2 concurrent) is
# the safe, fast choice; each variable is pinned to a GPU via CUDA_VISIBLE_DEVICES.
# A simple slot scheduler keeps both GPUs busy: whenever a GPU frees, the next
# variable-year starts on it. NGPU and JOBS_PER_GPU are overridable.
#
# Total work: 7 vars x 2 years = 14 producer jobs, 2 at a time -> ~7 sequential
# "waves". At ~stride-1 overlap-96 each job is long, so this is still a multi-hour
# to ~day run, but ~7x faster than fully sequential single-GPU.
#
# Usage:
#   bash scripts/run_all_fields_parallel.sh
#   YEARS='2025' bash scripts/run_all_fields_parallel.sh          # 2025 only (7 jobs)
#   NGPU=2 JOBS_PER_GPU=1 OVERLAP=96 STRIDE=1 bash scripts/run_all_fields_parallel.sh
#
# Attach:  tmux attach -t fields_parallel
# Per-job logs: logs/fields_parallel_<ts>/<var>_<year>.log

set -uo pipefail

SESSION="fields_parallel"
ROOT="$HOME/mesonet_interpolation"
MINIFORGE="$HOME/miniforge3/etc/profile.d/conda.sh"

OVERLAP="${OVERLAP:-96}"
STRIDE="${STRIDE:-1}"
YEARS="${YEARS:-2025 2024}"
NGPU="${NGPU:-2}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"     # concurrent jobs per GPU (1 is safe for 48 GB)
VARS="${VARS:-air_temperature dew_point station_pressure solar_radiation wind_u wind_v relative_humidity}"

TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="${LOGDIR:-$ROOT/logs/fields_parallel_$TS}"
MAXJOBS=$(( NGPU * JOBS_PER_GPU ))

if [[ -z "${TMUX:-}" ]]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' exists.  attach: tmux attach -t $SESSION"; exit 1
  fi
  mkdir -p "$LOGDIR"
  echo "launching parallel producer in tmux '$SESSION'"
  echo "  vars: $VARS"
  echo "  years: $YEARS   overlap=$OVERLAP stride=$STRIDE"
  echo "  GPUs: $NGPU  jobs/GPU: $JOBS_PER_GPU  -> $MAXJOBS concurrent"
  echo "  logs -> $LOGDIR   attach: tmux attach -t $SESSION"
  tmux new-session -d -s "$SESSION" \
    "OVERLAP='$OVERLAP' STRIDE='$STRIDE' YEARS='$YEARS' NGPU='$NGPU' \
     JOBS_PER_GPU='$JOBS_PER_GPU' VARS='$VARS' LOGDIR='$LOGDIR' bash '$0' --inside \
     2>&1 | tee '$LOGDIR/master.log'"
  exit 0
fi

mkdir -p "$LOGDIR"
source "$MINIFORGE"
set +u; conda activate mesonet-interp; set -u
cd "$ROOT"
stamp(){ date '+%Y-%m-%d %H:%M:%S'; }

echo "============================================================"
echo " PARALLEL PRODUCER  started $(stamp)"
echo " vars: $VARS"
echo " years: $YEARS  overlap=$OVERLAP stride=$STRIDE  ${MAXJOBS} concurrent on ${NGPU} GPU(s)"
echo " logs -> $LOGDIR"
echo "============================================================"

# build the job list (var, year)
jobs=()
for Y in $YEARS; do
  for V in $VARS; do
    jobs+=("$V:$Y")
  done
done
echo "total jobs: ${#jobs[@]}  (2 at a time)"

# slot scheduler: track a background PID per slot; each slot maps to a GPU.
declare -a slot_pid
declare -a slot_desc
for ((s=0; s<MAXJOBS; s++)); do slot_pid[$s]=0; slot_desc[$s]=""; done

gpu_for_slot(){ echo $(( $1 % NGPU )); }

launch_job(){   # slot, var, year
  local slot="$1" var="$2" year="$3"
  local gpu; gpu=$(gpu_for_slot "$slot")
  local log="$LOGDIR/${var}_${year}.log"
  echo "  [$(stamp)] slot $slot GPU $gpu -> $var $year  ($log)"
  CUDA_VISIBLE_DEVICES="$gpu" \
    python scripts/produce_field_grid.py --variable "$var" --year "$year" \
      --stride-hours "$STRIDE" --overlap "$OVERLAP" > "$log" 2>&1 &
  slot_pid[$slot]=$!
  slot_desc[$slot]="$var $year"
}

ji=0
fail=0
# prime the slots
for ((s=0; s<MAXJOBS && ji<${#jobs[@]}; s++)); do
  IFS=: read -r v y <<< "${jobs[$ji]}"; ji=$((ji+1))
  launch_job "$s" "$v" "$y"
done

# poll: when a slot's job finishes, launch the next job on it
while :; do
  running=0
  for ((s=0; s<MAXJOBS; s++)); do
    pid=${slot_pid[$s]}
    if [[ $pid -ne 0 ]]; then
      if kill -0 "$pid" 2>/dev/null; then
        running=$((running+1))
      else
        wait "$pid"; rc=$?
        if [[ $rc -eq 0 ]]; then echo "  [$(stamp)] done: ${slot_desc[$s]}"
        else echo "  [$(stamp)] FAIL (rc=$rc): ${slot_desc[$s]}  see log"; fail=$((fail+1)); fi
        slot_pid[$s]=0; slot_desc[$s]=""
        if [[ $ji -lt ${#jobs[@]} ]]; then
          IFS=: read -r v y <<< "${jobs[$ji]}"; ji=$((ji+1))
          launch_job "$s" "$v" "$y"; running=$((running+1))
        fi
      fi
    fi
  done
  [[ $running -eq 0 && $ji -ge ${#jobs[@]} ]] && break
  sleep 15
done

echo "============================================================"
echo " PARALLEL PRODUCER  finished $(stamp)   ($fail failures)"
echo " analyses -> outputs/precip_analysis/analysis_<var>_hourly_<year>.zarr"
echo " logs     -> $LOGDIR"
echo "============================================================"
