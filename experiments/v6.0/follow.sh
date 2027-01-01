#!/bin/bash
# One diagnostic follow-up for each newly flagged population.
set -euo pipefail
cd "$(dirname "$0")"
id=$1
read -r state step bank < <(python3 audit.py status raw "$id")
if [[ $state == inspect ]];then
  python3 inspect_paths.py "$id"
  reason=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1]));print("10k check:",max(d["categories"],key=d["categories"].get),"and worst direction",d["min"])' "raw/$id/$step.json")
  bash review.sh "$id" "$step" "$reason"
  python3 inspect_paths.py "$id"
fi
