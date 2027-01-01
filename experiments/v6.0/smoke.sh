#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for name in map independent;do
 filter(){ sed -E '/^(point|end curve) /s/ [0-9]+$//' "$1"; }
 diff -q <(filter build/before-$name.txt) <(filter build/after-$name.txt)
done
../v2.0/build/experiment association test
export ROOT=build/check
bash run.sh init
awk '$2==1601 && $1!="control"{print NR}' "$ROOT/plan" | xargs -P4 -I@ bash run.sh smoke @ 0 1 0 0 one
awk '$2==1601 && ($1=="initial"||$1=="control"){print NR}' "$ROOT/plan" | xargs -P4 -I@ bash run.sh smoke @ 0 32 1 1 32
bash run.sh smoke 4 0 16 0 0 16
bash run.sh smoke 4 16 32 0 0 split
cmp "$ROOT/4/32.bin" "$ROOT/4/split.bin"
bash run.sh smoke 4 32 32 1 1 replay
cmp <(gzip -dc "$ROOT/4/32.trace.gz") <(gzip -dc "$ROOT/4/replay.trace.gz")
python3 audit.py smoke "$ROOT"
python3 test_measures.py
g++ -std=c++17 -O0 check.cpp -o build/check-round
build/check-round
