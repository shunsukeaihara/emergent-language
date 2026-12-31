#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=raw/curves
limits=()
if (( $# )); then
  [[ $# == 1 && ( $1 == --limited || $1 == --trace-final ) ]] || exit 2
  out=raw/limited
  limits=(--max-message 16 --max-time 64)
  if [[ $1 == --trace-final ]]; then
    out=raw/traces
    limits+=(--trace-final)
  fi
fi
mkdir -p "$out"
sha256sum Makefile *.hpp *.cpp curves.sh ../v1.0/{model,rnn}.hpp >"$out/version"
{ git rev-parse HEAD; uname -sm; g++ --version; lscpu | grep 'Model name'; } >"$out/environment"
run_curve(){
 local file="$out/${1}_${2}_${3}_${4}_${5}_${6}_${7}_${8}.txt"
 if ! (ulimit -t 900; ulimit -v 2097152; exec build/experiment "$@" "${limits[@]}" --curve 35 100 300 1000 3000 10000) >"$file" 2>"$file.err"; then
   echo "interrupted $file" >&2
 fi
}
for seed in {100..103}; do
 for model in flow/inverse/multi energy/mean/none rnn/map/none flow/independent/multi energy/independent/none rnn/independent/none; do
   while (( $(jobs -pr | wc -l) >= 4 )); do wait -n; done
   IFS=/ read -r gen reader transform <<<"$model"
   run_curve "$gen" "$reader" "$transform" 1 2 1 0 "$seed" &
 done
done
wait
