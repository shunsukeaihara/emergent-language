#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$(git branch --show-current)" = experiment-7
d=experiments/v7.0/build
mkdir -p "$d"
git rev-parse HEAD
uname -smr
g++ -dumpfullversion
python3 --version
bash experiments/v4.0/check_start.sh
python3 experiments/v4.0/partners/test_options.py
(cd experiments/v5.0 && python3 test_grid.py && python3 test_precision.py && python3 test_readers.py)
bin=experiments/v2.0/build/experiment
for reader in independent map; do
 test ! -e "$d/$1-$reader.txt"
 "$bin" rnn "$reader" none 1 3 1 0 1599 --side 4 --max-message 16 --max-time 128 --counts --balanced-partners --streams trial --reinstruct 1 --eval-bank 1 --trace-final --curve 32 > "$d/$1-$reader.txt"
done
"$bin" association test
"$bin" association --seed 1799 --pg 2 --rule 4 --reward 5 --aggregate 2 --role 1 --generator 1 --solo 0 --motor 2 --speech 1 --ts 1 --ta 1 --start 0 --end 32 --bank 1 --trace 1 --resume - --output "$d/$1" > "$d/$1.txt"
