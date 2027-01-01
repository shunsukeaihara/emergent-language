#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=raw/exchange
mkdir -p "$out"
sha256sum Makefile *.hpp *.cpp exchange.sh ../v1.0/{model,rnn}.hpp >"$out/version"
{ git rev-parse HEAD; uname -sm; g++ --version; lscpu | grep 'Model name'; } >"$out/environment"
probe(){
  local file="$out/${1}_${2}_${3}_${4}_${5}_${6}_${7}_${8}.txt"
  if ! (ulimit -t 900; ulimit -v 2097152; exec build/experiment "$@" --max-message 16 --max-time 64 --counts --independent-partners --exchange-final 256 --curve 10000) >"$file" 2>"$file.err"; then
    echo "interrupted $file" >&2
  fi
}
for seed in {100..103}; do
  for model in energy/independent/none rnn/map/none energy/mean/none flow/inverse/multi flow/independent/multi rnn/independent/none; do
    if [[ $model == rnn/independent/none && $seed == 103 ]]; then continue; fi
    IFS=/ read -r gen reader transform <<<"$model"
    for condition in '3 2 0' '2 2 0' '3 1 1' '3 1 0' '2 1 1' '2 1 0'; do
      read -r n dialogs solo <<<"$condition"
      while (( $(jobs -pr | wc -l) >= 4 )); do wait -n; done
      probe "$gen" "$reader" "$transform" 1 "$n" "$dialogs" "$solo" "$seed" &
    done
  done
done
wait
