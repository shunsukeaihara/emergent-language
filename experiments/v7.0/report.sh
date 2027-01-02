#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
diff -u raw/plan <(bash plan.sh)
python3 progress.py --save
for i in {1..16}; do
 if [[ -d raw/$i ]];then
  python3 analyze.py "$i"
  python3 paths.py "$i"
 fi
done
python3 paths.py
python3 compare.py
python3 paired_actions.py
python3 verify.py
