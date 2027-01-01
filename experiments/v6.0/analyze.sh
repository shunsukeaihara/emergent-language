#!/bin/bash
# Only reads existing trials. No model commands.
set -euo pipefail
cd "$(dirname "$0")"
id=$1
read -r state step bank < <(python3 audit.py status raw "$id")
case $state in
 reached)
   python3 -c 'from audit import *; read(Path("raw"),int(sys.argv[1]),"confirm",int(sys.argv[2]),2046,True)' "$id" "$step"
   python3 formation.py "$id";;
 inspect|unconfirmed) ;;
 *) exit 1;;
esac
python3 diagnose.py "$id"
python3 behavior.py "$id"
