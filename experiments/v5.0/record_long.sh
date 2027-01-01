#!/usr/bin/env bash
# 通常の最終評価だけを保存。例（ルートから）
# bash experiments/v5.0/record_long.sh 1201
# bash experiments/v5.0/record_long.sh 1202
# 出力 raw/normal128/<種>.csv （1試行1行、座標は左上から1始まり）。
# 既存の記録を優先。記録がなければ同じ種・設定で学習から再現する。
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 && $1 =~ ^120[0-7]$ ]] || exit 2
dir=raw/normal128
mkdir -p "$dir"
base="$dir/$1"
exe=../v2.0/build/experiment
if [[ ! -e $base.log ]]; then
    make -C ../v2.0
    [[ ! -e $base.state ]]
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn independent none 1 3 1 0 "$1" \
        --side 4 --max-message 16 --max-time 128 --counts --balanced-partners \
        --streams trial --reinstruct 1 --eval-initial --words --trace-final --grid-save "$base.state" \
        --curve 35 100 300 1000 3000 5000 7000 10000 15000 20000 25000 30000 35000 40000) \
        > "$base.partial" 2>"$base.err"
    mv "$base.partial" "$base.log"
fi
# Match the original peer/self counts, costs and outcomes before using a reproduction.
python3 - "$1" "$base" <<'PY'
import csv
import sys
from pathlib import Path
from full_log import export, check

seed,base = sys.argv[1:]
source = Path(base+'.log')
data = source.read_text().splitlines()
config = data[0].split()
check(config[8]==seed and config[config.index('--max-time')+1]=='128' and
      config[-1]=='40000' and config[config.index('--side')+1]=='4',source)
with open('long_runs.csv') as f:
    reference = [r for r in csv.DictReader(f) if r['seed']==seed and r['limit']=='128']
totals = {}
for line in data:
    values = line.split()
    if values[0]=='point':
        step = values[1]
    if values[0]=='eval':
        key = step,values[1],values[2]
        sums = totals.setdefault(key,[0]*13)
        for idx,value in enumerate(values[5:]):
            sums[idx]+=int(value)
check(len(totals)==len(reference)==60,seed)
for row in reference:
    key = row['rounds'],row['matched'],row['own']
    check(totals[key]==list(map(int,list(row.values())[6:])),key)
export(source,Path(base+'.csv'))
PY
