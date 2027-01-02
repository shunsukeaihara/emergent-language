#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bin=../v2.0/build/experiment
"$bin" association test
for version in old new;do
 exe="$bin"
 if [[ $version == old ]];then exe=build/old;fi
 "$exe" association --seed 1798 --pg 2 --rule 4 --reward 5 --aggregate 2 --role 1 --generator 1 --solo 0 --motor 2 --speech 1 --ts 1 --ta 1 --stage 0 --aux 0 --separate 1 --start 0 --end 32 --bank 1 --trace 1 --resume - --output build/$version > build/$version.txt
done
for ext in bin heard trace self;do cmp build/{old,new}."$ext";done
diff <(head -n-1 build/old.txt) <(head -n-1 build/new.txt)
export ROOT=build/smoke
bash run.sh init
awk '$1==1801{print NR,1}' "$ROOT/plan" | xargs -P4 -n2 bash run.sh smoke
cmp <(tail -n+2 build/old.bin) <(tail -n+2 "$ROOT/1/32.bin" | head -c 6816)
