#!/bin/bash
# Run a contiguous phase of the frozen plan, at most four learners at once.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $1 == one ]]; then
 id=$2
 mkdir -p "raw/$id"
 log=raw/$id/progress.log
 if [[ ! -f raw/$id/history ]]; then
  bash run.sh run "$id" >>"$log"
 fi
 bash follow.sh "$id" >>"$log" || {
  code=$?
  if [[ $code == 3 ]]; then echo "paired review needed: $id"; exit 0; fi
  exit "$code"
 }
 bash diagnose.sh "$id" >>"$log"
 echo "finished $id"
 exit
fi
case $1 in
 2) first=9; last=32;;
 3) first=33; last=384;;
 *) exit 2;;
esac
diff raw/plan <(bash plan.sh)
for ((i=1;i<first;i++));do
 read -r state step bank < <(python3 status.py raw "$i")
 case $state in
  maintained|lost|budget) ;;
  *) test -e "raw/$i/$step.stop" || { echo "pending $i" >&2; exit 1; };;
 esac
done
seq "$first" "$last" | xargs -P4 -n1 bash batch.sh one
python3 report.py
