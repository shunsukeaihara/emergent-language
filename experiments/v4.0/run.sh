#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 ]] || exit 2
limits=(16 2)
case $1 in
    pilot) seeds=(399) ;;
    explore) seeds=({400..407}) ;;
    verify)
        python3 analyze.py explore --require-pass
        seeds=({500..529})
        limits=(2) ;;
    *) exit 2 ;;
esac

make -C ../v2.0
exe=../v2.0/build/experiment
out=raw/$1
mkdir -p raw
mkdir "$out" # Never replace prior records, including interrupted trials.
sha256sum "$exe" ../v2.0/{Makefile,*.cpp,*.hpp} ../v1.0/{model,rnn}.hpp run.sh >"$out/version"
{ git rev-parse HEAD; uname -smr; g++ --version; python3 --version; LC_ALL=C lscpu | grep 'Model name'; } >"$out/environment"

run_one() {
    local seed=$1 repeat=$2 limit=$3 file="$out/$1_$2_$3"
    local status=0
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn map none 1 2 1 0 "$seed" \
        --max-message "$limit" --max-time 64 --counts --independent-partners \
        --reinstruct "$repeat" --streams trial --histogram --swap-all --swap-same \
        --curve 35 100 300 1000 3000 10000) >"$file.txt" 2>"$file.err" || status=$?
    echo "$status" >"$file.status"
    echo "$file exit=$status $(tail -1 "$file.txt" | cut -c1-80)"
}
for seed in "${seeds[@]}"; do
    for limit in "${limits[@]}"; do
        for repeat in 1 0; do
            while (( $(jobs -pr | wc -l) >= 4 )); do wait -n; done
            run_one "$seed" "$repeat" "$limit" &
        done
    done
done
wait
