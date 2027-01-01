#!/bin/bash
# Emit candidate runs only. Appending them to the ledger is a separate step.
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
 repeat) seeds=(1602); pgs=(0 2);;
 validation) seeds=({1701..1708}); pgs=(0 1 2);;
 *) exit 1;;
esac
candidates=$(python3 select_conditions.py "$1")
[[ -n $candidates ]] || exit 0
while read -r w r n;do
 for seed in "${seeds[@]}";do
  for pg in "${pgs[@]}";do
   rule="$w $r $n"
   if ((pg==1));then rule="0 0 0";fi
   for m in {1..4};do
    echo "$1 $seed $pg $rule 1 1 0 $((2*((m-1)%2))) $(((m-1)/2)) 1 1"
   done
  done
 done
done <<<"$candidates"
