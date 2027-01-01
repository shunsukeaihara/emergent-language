#!/bin/bash
set -eu
emit(){
 local pg=$1 w=$2 r=$3 n=$4 m=$5
 local motor=$((2*((m-1)%2))) speech=$(((m-1)/2))
 echo "$phase $seed $pg $w $r $n ${6:-1} ${7:-1} ${8:-0} ${9:-$motor} $speech ${10:-1} ${11:-1}"
}
for seed in 1601 1602;do
 phase=initial
 for m in 1 4;do emit 1 0 0 0 "$m"; emit 2 4 5 2 "$m";done
done
for seed in 1601 1602;do
 phase=direction
 for m in {1..4};do
 if ((m==2||m==3));then emit 1 0 0 0 "$m";fi
 for w in {1..4};do for pg in 0 2;do
 if ((pg==2&&w==4&&(m==1||m==4)));then continue;fi
 emit "$pg" "$w" 5 2 "$m"
 done;done;done
done
phase=scale
seed=1601
for r in {1..6};do for n in 1 2;do
 if ((r==5&&n==2));then continue;fi
 for w in {1..4};do for pg in 0 2;do for m in {1..4};do
 emit "$pg" "$w" "$r" "$n" "$m"
 done;done;done
done;done
for seed in 1601 1602;do
 phase=control
 for w in 2 3;do for role in 2 3; do emit 2 "$w" 5 2 4 "$role";done;done
 for g in 2 3;do for m in 1 3;do emit 2 3 5 2 "$m" 1 "$g";done;done
 for d in {0..3};do emit 2 2 5 2 1 1 1 1 "$d";done
 for s in 0.5 1 2;do for a in 0.5 1 2;do
 if [[ $s$a != 11 ]];then
 emit 1 0 0 0 4 1 1 0 2 "$s" "$a"
 emit 2 4 5 2 4 1 1 0 2 "$s" "$a"
 fi
 done;done
done
