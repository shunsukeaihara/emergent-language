#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

# All runs in the comparison use the same settings. Only the seed changes.
settings=(
    --model grounded
    --language-lr 1/15 --motor-lr 1/5
    --suppress-utterance --suppress-interpretation
    --passes 3100 --repeats 160
)
seeds=({0..29})

case "${1:-}" in
    --compare) shift ;;
    --report) exec python3 summarize.py --boundaries "${seeds[@]}" ;;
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
    printf 'start %s\n' "${cmd[*]}" >>raw/runs.log
    "${cmd[@]}" || status=$?
    printf 'exit=%s %s\n' "$status" "${cmd[*]}" >>raw/runs.log
    return "$status"
}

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
