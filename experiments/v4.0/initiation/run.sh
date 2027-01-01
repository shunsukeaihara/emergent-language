#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 ]] || exit 2
case $1 in
    pilot) seeds=(599) ;;
    explore) python3 summary.py pilot; seeds=({600..615}) ;;
    verify) python3 summary.py explore --require-pass; seeds=({700..729}) ;;
    *) exit 2 ;;
esac

make -C ../../v2.0
exe=../../v2.0/build/experiment
out=raw/$1
mkdir -p raw
mkdir "$out"
sha256sum "$exe" ../../v2.0/{Makefile,*.hpp,*.cpp} ../../v1.0/{model,rnn}.hpp run.sh >"$out/version"
if [[ $1 != pilot ]]; then cmp raw/pilot/version "$out/version"; fi
{ git rev-parse HEAD; uname -smr; g++ --version; python3 --version; LC_ALL=C lscpu | grep 'Model name'; } >"$out/environment"

run_one() {
    local seed=$1 k=$2 file="$out/$1_$2" status=0
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn map none 1 2 1 0 "$seed" \
        --max-message 2 --max-time 64 --counts --independent-partners \
        --reinstruct 0 --streams trial --require-start-rounds "$k" \
        --eval-required-start --eval-initial --message-probabilities \
        --probe-draws-per-half 512 --task-counts --histogram --swap-all --swap-same \
        --curve 35 100 300 600 1000 1500 2000 2500 3000 3500 4000 5000 7000 10000) \
        >"$file.txt" 2>"$file.err" || status=$?
    echo "$status" >"$file.status"
    echo "$file exit=$status $(tail -1 "$file.txt" | cut -c1-80)"
}
for seed in "${seeds[@]}"; do
    for k in 0 3000; do
        while (( $(jobs -pr | wc -l) >= 4 )); do wait -n; done
        run_one "$seed" "$k" &
    done
done
wait
python3 summary.py "$1"
