#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make
[[ $# == 0 || ( $# == 1 && $1 == normal ) ]] || exit 2
mkdir -p raw
python3 records.py manifest >raw/manifest.new
sha256sum Makefile *.cpp *.hpp *.py run.sh ../v2.0/{math,model,simulation,pool}.hpp \
  ../v1.0/{model,rnn}.hpp ../v2.0/{exchange,factorial}_runs.csv build/evaluate >raw/version.new
if [[ -e raw/version ]]; then
  cmp raw/version{,.new}
  cmp raw/manifest{,.new}
else
  mv raw/manifest{.new,}
  mv raw/version{.new,}
  { git rev-parse HEAD; uname -sm; g++ --version; python3 --version; lscpu | grep 'Model name'; } >raw/environment
fi

evaluate() {
  local name=$1 weights=$2 seed=$3 mode=$4 site=$5 same=$6
  local file=raw/$mode/$name.txt
  mkdir -p "raw/$mode"
  if [[ -f $file ]]; then return; fi
  local remaining=900 prior tag inputs rows ns
  for prior in raw/*/"$name.txt"; do
    [[ -f $prior ]] || continue
    read -r tag inputs rows ns < <(tail -n 1 "$prior")
    [[ $tag == complete ]]
    remaining=$((remaining - (ns+999999999)/1000000000))
  done
  (( remaining > 0 ))
  (ulimit -t "$remaining"; ulimit -v 2097152; exec build/evaluate --weights "$weights" \
    --site "$site" --same-length "$same" --eval-seed "$seed") >"$file.tmp" 2>"$file.err"
  mv "$file.tmp" "$file"
}

batch() {
  local name weights seed hash
  local -a pids=()
  while read -r name weights seed hash; do
    evaluate "$name" "$weights" "$seed" "$@" &
    pids+=("$!")
    if (( ${#pids[@]} == 4 )); then
      wait "${pids[0]}"
      pids=("${pids[@]:1}")
    fi
  done <raw/manifest
  for pid in "${pids[@]}"; do wait "$pid"; done
}

batch normal normal 0
python3 records.py verify
if [[ ${1:-} == normal ]]; then exit 0; fi
batch first first 0
batch later later 0
batch all all 0
batch length all 1
python3 analyze.py
