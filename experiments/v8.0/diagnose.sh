#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
id=$1
read -r state step bank < <(python3 status.py raw "$id")
dir=raw/$id
case $state in
 maintained|lost) python3 analyze.py "$dir"/analyze-*.txt;;
 budget|inspect|train)
  python3 analyze.py "$dir/$step.txt"
  build/inspect "$id" "$step" |gzip > "$dir/$step.update.tmp"
  mv "$dir/$step.update.tmp" "$dir/$step.update.gz";;
 *) exit 2;;
esac
python3 spread.py "$id" "$step"
