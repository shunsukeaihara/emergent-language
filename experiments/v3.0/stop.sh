#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make
out=raw/stop
mkdir -p "$out"
python3 records.py verify
python3 records.py manifest >"$out/manifest.new"
cmp raw/manifest "$out/manifest.new"
sha256sum Makefile *.hpp *.cpp stop.sh records.py ../v2.0/{model,simulation,math,pool}.hpp \
  ../v1.0/{rnn,model}.hpp build/evaluate raw/manifest >"$out/version.new"
if [[ -f $out/version ]]; then
  cmp "$out/version" "$out/version.new"
else
  mv "$out/version.new" "$out/version"
  { git rev-parse HEAD; uname -sm; g++ --version; python3 --version; lscpu | grep 'Model name'; } >"$out/environment"
fi

run_one() {
  local name=$1 file=$2 seed=$3 mode=$4
  shift 4
  local dest="$out/$mode/$name.txt"
  if [[ ! -f $dest ]]; then
    # Seven evaluations per population, <= 896 CPU seconds combined.
    (ulimit -t 128; ulimit -v 2097152; exec build/evaluate --weights "$file" "$@" --eval-seed "$seed") \
      >"$dest.tmp" 2>"$dest.err"
    mv "$dest.tmp" "$dest"
  fi
  grep -q '^complete ' "$dest"
  if [[ $mode == normal ]]; then
    diff <(head -n -1 "raw/normal/$name.txt") <(head -n -1 "$dest")
  fi
}

batch() {
  local mode=$1
  shift
  mkdir -p "$out/$mode"
  export -f run_one
  export out
  cut -d' ' -f1-3 raw/manifest | xargs -n3 -P4 bash -ec \
    'run_one "${@: -3}" "${@:1:$#-3}"' _ "$mode" "$@"
  echo "$mode complete"
}

batch normal --site normal --same-length 0
if [[ ${1:-} == normal ]]; then exit; fi
batch neutral --signal neutral --stop learned --observe current
batch blind   --signal neutral --stop blind   --observe current
batch oracle  --signal neutral --stop oracle  --observe current
batch initial --signal neutral --stop learned --observe initial
batch a       --signal a       --stop learned --observe current
batch b       --signal b       --stop learned --observe current
python3 stop_summary.py
