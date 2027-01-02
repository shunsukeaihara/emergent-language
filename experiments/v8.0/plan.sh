#!/bin/bash
set -eu
for phase in 1 2 3; do
 for seed in 1801 1802; do
  for n in 3 2 5 9; do
   for role in 1 2 3; do
    for x in 0 1 2 3; do
     group=3
     if ((n==3 && role==1)); then group=$((1+(x>0))); fi
     if ((group!=phase)); then continue; fi
     for critic in 0 1; do
      for clip in 0 1; do
       echo "$seed $n $role $x $critic $clip"
      done
     done
    done
   done
  done
 done
done
