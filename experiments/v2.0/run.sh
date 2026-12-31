#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p raw
sha256sum Makefile *.hpp *.cpp run.sh ../v1.0/{model,rnn}.hpp >raw/version
{ git rev-parse HEAD; uname -sm; g++ --version; lscpu | grep 'Model name'; } >raw/environment
run_setting(){
 local failures=0 seed file
 for seed in {100..129}; do
 file="raw/${1}_${2}_${3}_${4}_${5}_${6}_${7}_$seed.txt"
 if ! (ulimit -t 30; ulimit -v 1048576; exec build/experiment "$@" "$seed") >"$file" 2>"$file.err"; then
 echo "interrupted $file" >&2
 continue
 fi
 if ! grep -q '^end pass ' "$file"; then failures=$((failures+1)); fi
 if (( failures == 4 )); then break; fi
 done
}
for phase in 'rnn/map/none rnn/independent/none energy/mean/none energy/independent/none flow/inverse/multi flow/independent/multi' \
 'rnn/once/none rnn/posterior/none energy/sample/none energy/coupled/none flow/inverse/fixed flow/inverse/rotate'; do
 for model in $phase; do
 IFS=/ read -r gen reader transform <<<"$model"
 for training in '1 0' '1 1' '2 0'; do
 for n in 2 3; do
 while (( $(jobs -pr | wc -l) >= 3 )); do wait -n; done
 run_setting "$gen" "$reader" "$transform" 1 "$n" $training &
 done
 done
 done
 wait
done
