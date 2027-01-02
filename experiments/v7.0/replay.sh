#!/bin/bash
# Diagnostic replays reproduce the stored weights before reporting a peak.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
g++ -std=c++17 -O3 -ffp-contract=off inspect.cpp -o build/inspect
for id in 3 5 6; do
 end=55000
 if [[ $id == 3 ]];then end=45000;fi
 build/inspect "$id" "$end" > "raw/$id/peak" 2> "raw/$id/windows"
 cat "raw/$id/windows"
 sort -k13,13gr "raw/$id/peak" | sed -n '1,2p'
done
for pair in 5-65000 9-70000; do
 build/inspect "${pair%-*}" "${pair#*-}" > "raw/$pair.peak" 2> "raw/$pair.windows"
 cat "raw/$pair.windows"
 sort -k13,13gr "raw/$pair.peak" | sed -n '1p'
done
