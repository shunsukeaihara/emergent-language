#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash ../v4.0/check_start.sh
python3 ../v4.0/partners/test_options.py
../v2.0/build/experiment rnn independent none 1 3 1 0 1199 \
  --max-message 16 --max-time 64 --counts --balanced-partners --streams trial \
  --reinstruct 1 --eval-initial --peer-probe --replay-all --replay-same \
  --curve 35 > build/after.txt
normalize() { sed -E '/^(point |end curve )/s/ [0-9]+$//' "$1"; }
diff -u <(normalize build/before.txt) <(normalize build/after.txt)
python3 test_grid.py
