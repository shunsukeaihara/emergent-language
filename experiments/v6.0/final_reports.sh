#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for id in "$@";do
 read -r state step bank < <(python3 audit.py status raw "$id")
 if [[ $state == reached ]];then
  if ! [[ -s raw/$id/analyze/groups.csv ]];then bash analyze.sh "$id" >raw/$id/report;fi
  if ! [[ -s raw/$id/analyze/listeners.json ]];then python3 listeners.py "$id";fi
 elif [[ $state == inspect || $state == unconfirmed ]];then
  if ! [[ -s raw/$id/$step/groups.csv ]];then bash analyze.sh "$id" >raw/$id/report;fi
 else exit 1;fi
done
