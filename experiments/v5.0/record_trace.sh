#!/usr/bin/env bash
# Recover the identical normal evaluation from the checkpoint, without updating.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
exe=$(realpath "${1:-../v2.0/build/experiment}")
track=()
if (( $# <= 1 )); then
    reader=independent seed=1199 limit=64 dir=raw/precision
else
    [[ $# == 4 && $2 =~ ^(map|independent)$ && $3 =~ ^[0-9]+$ && $4 =~ ^[1-9][0-9]*$ ]]
    reader=$2 seed=$3 limit=$4 dir=raw/readers/$2-$3-$4
    track=("$reader" "$seed" "$limit")
fi
read -r step status < <(python3 precision.py "${track[@]}")
[[ $status != continue && $status != reached ]]
cd "$dir"
[[ $(sha256sum "$exe" | cut -d' ' -f1) == $(cat version) ]]
name=$step
bank=$((step/5000))
if [[ -e holdout.txt ]]; then
    name=holdout
    step=$((step-5000))
    bank=2047
fi
"$exe" rnn "$reader" none 1 3 1 0 "$seed" --side 4 --max-message 16 --max-time "$limit" \
    --counts --balanced-partners --streams trial --reinstruct 1 --eval-bank "$bank" \
    --grid-resume "$step.state" --trace-final --curve "$step" > trace.log
diff -u <(grep '^eval ' "$name.txt") <(grep '^eval ' trace.log)
awk '$1=="trace" && $3!=$4 && $7==0' trace.log > normal.log
[[ $(wc -l < normal.log) == 7200 ]]
python3 "$root/full_log.py" trace.log "$seed.csv"
