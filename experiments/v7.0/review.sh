#!/bin/bash
# At a first plateau, record the paths and check again 10,000 rounds later.
set -euo pipefail
cd "$(dirname "$0")"
id=$1
bash run.sh run "$id"
read -r state step bank < <(python3 ../v6.0/audit.py status raw "$id")
if [[ $state == inspect ]]; then
 python3 analyze.py "$id" | tee "raw/$id/$step.review"
 for n in "$step" "$((step+5000))"; do
  read -r state step bank < <(python3 ../v6.0/audit.py status raw "$id")
  if [[ $state != inspect || $step != "$n" ]]; then break; fi
  touch "raw/$id/$n.continue"
  bash run.sh run "$id"
 done
fi
python3 analyze.py "$id"
