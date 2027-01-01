#!/bin/bash
# Classify and verify recorded endpoints as training proceeds.
set -euo pipefail
cd "$(dirname "$0")"
for ((i=$1;i<=$2;i++));do
  while ! grep -Eq "^$i (inspect|unconfirmed|reached) " "raw/$3"; do sleep 10;done
  if [[ -f raw/$i/analyze.txt || -f raw/$i/confirm.txt ]];then
     bash analyze.sh "$i" >"raw/$i/report"
  else
     python3 inspect_paths.py "$i"
  fi
done
