#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# The seed sweep changes neither the model nor the learning rule.
LR=${LR:-1/60}
GAMMA=${GAMMA:-0.99}
FAILURE_REWARD=${FAILURE_REWARD:--1}
PASSES=${PASSES:-99200}
CPU_SECONDS=${CPU_SECONDS-60}
settings=(
    --model direct --lr "$LR" --gamma "$GAMMA" --failure-reward "$FAILURE_REWARD"
    --passes "$PASSES" --repeats 160
)
if [[ -n ${FROM_PASS:-} ]]; then
    settings+=(--from-pass "$FROM_PASS")
fi
if [[ ${SELF_DIALOGUE:-0} == 1 ]]; then
    settings+=(--self-dialogue)
fi
seeds=({0..29})

case "${1:-}" in
    --compare) shift ;;
    --report) exec python3 summarize.py --report "${seeds[@]}" ;;
    "") seeds=(0) ;;
    *) seeds=("$@"); shift "$#" ;;
esac
if (( $# )); then
    echo 'Usage: ./run.sh [SEED ... | --compare | --report]' >&2
    exit 1
fi

make -s build/experiment
mkdir -p raw
{
    git describe --always --dirty 2>/dev/null || echo 'unversioned'
    sha256sum build/experiment run.sh
} >>raw/runs.log

run_seed() {
    local seed=$1 status=0
    local cmd=(./build/experiment "${settings[@]}" --seed "$seed")
    printf 'start cpu=%s %s\n' "${CPU_SECONDS:-unlimited}" "${cmd[*]}" >>raw/runs.log
    local child elapsed trace="raw/training-lr${LR//\//_}-gamma${GAMMA//\//_}-failure${FAILURE_REWARD//\//_}${FROM_PASS:+-from$FROM_PASS}-passes${PASSES//\//_}-seed${seed}.log"
    if [[ ${SELF_DIALOGUE:-0} == 1 ]]; then
        trace=${trace/training/self}
    elif [[ -z ${FROM_PASS:-} || ${TRACE:-0} == 1 ]]; then
        export DIALOGUE_TRACE=1
    fi
    "${cmd[@]}" 2>"$trace" &
    child=$!
    if [[ -n ${CPU_SECONDS:-} ]]; then
        # Some containers accept RLIMIT_CPU but never deliver SIGXCPU.
        while elapsed=$(ps -p "$child" -o times=); do
            if (( elapsed >= CPU_SECONDS )); then
                printf 'budget cpu=%s %s\n' "$elapsed" "${cmd[*]}" >>raw/runs.log
                kill -TERM "$child" 2>/dev/null || true
                break
            fi
            sleep 1
        done
    fi
    wait "$child" || status=$?
    if (( status )); then
        echo "seed $seed exit $status (see raw/runs.log and $trace)" >&2
        tail -1 "$trace" >&2
    fi
    printf 'exit=%s %s\n' "$status" "${cmd[*]}" >>raw/runs.log
    return "$status"
}

if [[ -n ${CPU_SECONDS:-} && ! $CPU_SECONDS =~ ^[1-9][0-9]*$ ]]; then
    echo 'CPU_SECONDS must be positive' >&2
    exit 1
fi
jobs=${JOBS:-1}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be positive' >&2; exit 1; }
active=0 failed=0
declare -A seen
for seed in "${seeds[@]}"; do
    if [[ ! $seed =~ ^(0|[1-9][0-9]*)$ || -v seen[$seed] ]]; then
        echo "Invalid or duplicate seed: $seed" >&2
        exit 1
    fi
    seen[$seed]=1
done
for seed in "${seeds[@]}"; do
    run_seed "$seed" &
    active=$((active+1))
    if (( active == jobs )); then
        wait -n || failed=1
        active=$((active-1))
    fi
done
while (( active )); do
    wait -n || failed=1
    active=$((active-1))
done
exit "$failed"
