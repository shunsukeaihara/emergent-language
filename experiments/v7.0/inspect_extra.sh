#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
g++ -std=c++17 -O3 -ffp-contract=off inspect.cpp -o build/inspect
for pair in 12-40000 12-65000 12-90000 12-125000 15-45000 16-80000 15-155000; do
 build/inspect "${pair%-*}" "${pair#*-}" > "raw/$pair.peak" 2> "raw/$pair.windows"
 cat "raw/$pair.windows"
 sort -k13,13gr "raw/$pair.peak" | sed -n '1p'
done
