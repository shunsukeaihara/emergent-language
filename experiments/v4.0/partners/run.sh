#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 ]] || exit 2
case $1 in
    pilot) seeds=(799); sizes=(9 2) ;;
    explore) python3 summary.py pilot; seeds=({800..807}); sizes=(9 5 3 2) ;;
    verify) python3 summary.py explore --require-pass; seeds=({900..915}); sizes=(9 2) ;;
    *) exit 2 ;;
esac
make -C ../../v2.0
exe=../../v2.0/build/experiment
dir=raw/$1
mkdir -p raw
mkdir "$dir"
sha256sum "$exe" ../../v2.0/{Makefile,*.hpp,*.cpp} ../../v1.0/{model,rnn}.hpp run.sh >"$dir/version"
if [[ $1 != pilot ]]; then cmp raw/pilot/version "$dir/version"; fi
{ git rev-parse HEAD; uname -smr; g++ --version; python3 --version; LC_ALL=C lscpu | grep 'Model name'; } >"$dir/environment"

run_one() {
    local seed=$1 n=$2 file="$dir/$1_$2" status=0
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn independent none 1 "$n" 1 0 "$seed" \
        --max-message 16 --max-time 64 --counts --balanced-partners --streams trial \
        --reinstruct 1 --eval-initial --peer-probe --replay-all --replay-same \
        --curve 35 100 300 1000 3000 5000 7000 10000) \
        >"$file.txt" 2>"$file.err" || status=$?
    echo "$status" >"$file.status"
    echo "$file exit=$status $(tail -1 "$file.txt" | cut -c1-80)"
}
# Launch the largest populations first so the final wave has short runs.
for n in "${sizes[@]}"; do
    for seed in "${seeds[@]}"; do
        while (( $(jobs -pr | wc -l) >= 4 )); do wait -n; done
        run_one "$seed" "$n" &
    done
done
wait
