#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while true; do
 python3 review.py "$1" || {
   code=$?
   if ((code==1)) && python3 status.py raw "$1" | grep -Eq '^(budget|maintained|lost) '; then exit 0; fi
   exit "$code"
 }
 bash run.sh run "$1"
done
