#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=raw/vocabulary
mkdir -p "$out"
sha256sum Makefile *.hpp *.cpp curves.sh replay_factorial.sh ../v1.0/{model,rnn}.hpp >"$out/version"
{ git rev-parse HEAD; uname -sm; g++ --version; lscpu | grep 'Model name'; } >"$out/environment"
for condition in '2 1 1' '3 1 0' '3 1 1' '2 2 0' '3 2 0'; do
  read -r n dialogs solo <<<"$condition"
  for model in flow/inverse/multi energy/mean/none rnn/map/none flow/independent/multi energy/independent/none rnn/independent/none; do
    IFS=/ read -r gen reader transform <<<"$model"
    args=("$gen" "$reader" "$transform" 1 "$n" "$dialogs" "$solo" 100)
    file="$out/${gen}_${reader}_${transform}_1_${n}_${dialogs}_${solo}_100.txt"
    (ulimit -t 900; ulimit -v 2097152; exec build/experiment "${args[@]}" --max-message 16 --max-time 64 --counts --independent-partners --trace-final --curve 10000) >"$file" 2>"$file.err"
  done
done
