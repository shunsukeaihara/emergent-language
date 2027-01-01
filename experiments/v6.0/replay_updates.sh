#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 cells.py 72
g++ -std=c++17 -ffp-contract=off -O3 replay_update.cpp -o build/replay_update
# Descriptive post-hoc check, not a stopping criterion.
awk -F, 'NR>1 && $6>2*$4 {print $1,$2}' raw/cell.csv | xargs -P4 -n2 bash -c '
  set -eu
  file=raw/$1/$2.checked
  if ! grep -qs "^verified " "$file";then
    build/replay_update "$1" "$2" >"$file.tmp"
    mv "$file.tmp" "$file"
  fi
' replay
