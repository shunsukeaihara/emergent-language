#!/bin/bash
# One documented 10k follow-up, without skipping the intermediate evaluation.
set -euo pipefail
id=$1
step=$2
why=$3
read -r state at bank < <(python3 audit.py status raw "$id")
[[ $state == inspect && $at == "$step" ]]
for r in "$step" "$((step+5000))";do
 echo "$why" > "raw/$id/$r.continue"
done
bash run.sh run "$id"
