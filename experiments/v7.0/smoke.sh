#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for reader in independent map; do
 filter(){ sed -E '/^(point|end curve) /s/ [0-9]+$//' "build/$1-$reader.txt"; }
 diff -q <(filter before) <(filter after)
done
for ext in bin trace heard; do cmp build/{before,after}."$ext"; done
g++ -std=c++17 check.cpp -o build/test
build/test
g++ -std=c++17 ../v6.0/check.cpp -o build/check
build/check
python3 ../v6.0/test_measures.py
export ROOT=build/check7
bash run.sh init
for i in {1..15..2}; do
 bash run.sh smoke "$i" 0 32 1 1 32
 bash run.sh smoke "$i" 0 16 0 0 16
 bash run.sh smoke "$i" 16 32 0 0 split
 cmp "$ROOT/$i/"{32,split}.bin
done
cmp <(tail -n+2 build/before.trace) <(gzip -dc "$ROOT/1/32.trace.gz" | tail -n+2)
cmp <(tail -n+2 build/before.bin) <(tail -n+2 "$ROOT/1/32.bin")
PYTHONPATH=../v6.0 python3 - <<'PY'
from audit import *
from self_eval import load
root=Path('build/check7')
for i in range(1,17,2):
 v,data=read(root,i,32,32,1,True,True)
 load(root/str(i),32)
 lines=(root/str(i)/'32.txt').read_text().splitlines()
 assert sum(int(l.split()[1]) for l in lines if l.startswith('self'))==1536*(i!=1)
 assert (float(lines[1].split()[-1])>0)==(i>=5)
 assert (float(lines[2].split()[1])>0)==(i in (7,9,15))
 print(i,lines[1],sum(v))
PY
