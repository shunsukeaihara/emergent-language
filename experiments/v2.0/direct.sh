#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=raw/direct
mkdir -p "$out"
sha256sum Makefile *.hpp *.cpp direct.sh ../v1.0/{model,rnn}.hpp >"$out/version"
{ git rev-parse HEAD; uname -sm; g++ --version; lscpu | grep 'Model name'; } >"$out/environment"
for n in 2 3; do
  for model in flow/inverse/multi energy/mean/none rnn/map/none flow/independent/multi energy/independent/none rnn/independent/none; do
    IFS=/ read -r gen reader transform <<<"$model"
    file="$out/${gen}_${reader}_${transform}_1_${n}_1_1_100.txt"
    (ulimit -t 900; ulimit -v 2097152; exec "${SIMULATOR:-build/experiment}" "$gen" "$reader" "$transform" 1 "$n" 1 1 100 --max-message 16 --max-time 64 --counts --independent-partners --direct-final --curve 10000) >"$file" 2>"$file.err"
  done
done
