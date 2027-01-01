#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 ]] || exit 2
limits=(64 10)
parallel=4
sides=(2 4)
extra=()
replay=(--directions --replay-all --replay-same)
case $1 in
    long) replay=(); seeds=({1200..1207}); limits=(64 128); sides=(4)
          extra=(15000 20000 25000 30000 35000 40000) ;;
    pilot) seeds=(1199) ;;
    explore) python3 summary.py pilot --require-pass; seeds=({1200..1207}) ;;
    verify) python3 summary.py explore --require-pass; seeds=({1100..1115}); limits=(10) ;;
    *) exit 2 ;;
esac
make -C ../v2.0
exe=../v2.0/build/experiment
dir=raw/$1
mkdir -p raw
mkdir "$dir"
mkdir -p "raw/dialogues/$1"
sha256sum "$exe" ../v2.0/{Makefile,*.hpp,*.cpp} ../v1.0/{model,rnn}.hpp run.sh >"$dir/version"
if [[ $1 == long ]]; then cmp "build/$1-version" "$dir/version"; fi
if [[ $1 == explore || $1 == verify ]]; then cmp raw/pilot/version "$dir/version"; fi
{ git rev-parse HEAD; uname -smr; g++ --version; python3 --version; LC_ALL=C lscpu | grep 'Model name'; } >"$dir/environment"
run_one() {
    local seed=$1 side=$2 limit=$3 file="$dir/${1}_${2}_$3" status=0
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn independent none 1 3 1 0 "$seed" \
        --side "$side" --max-message 16 --max-time "$limit" --counts --balanced-partners \
        --streams trial --reinstruct 1 --eval-initial --words "${replay[@]}" --trace-final \
        --curve 35 100 300 1000 3000 5000 7000 10000 "${extra[@]}") \
        >"$file.txt" 2>"$file.err" || status=$?
    if (( status==0 )); then
        python3 full_log.py "$file.txt" "raw/dialogues/${dir##*/}/${file##*/}.csv" \
            2>>"$file.err" || status=$?
    fi
    echo "$status" >"$file.status"
    echo "$file exit=$status $(tail -1 "$file.txt" | cut -c1-80)"
}
for limit in "${limits[@]}"; do
    for seed in "${seeds[@]}"; do
        for side in "${sides[@]}"; do
            while (( $(jobs -pr | wc -l) >= parallel )); do wait -n; done
            run_one "$seed" "$side" "$limit" &
        done
    done
done
wait
