#!/usr/bin/env bash
# Recover the identical normal evaluation from the checkpoint, without updating.
set -euo pipefail
cd "$(dirname "$0")"
read -r step status < <(python3 precision.py)
[[ $status != continue && $status != reached ]]
cd raw/precision
exe=${1:-../../../v2.0/build/experiment}
[[ $(sha256sum "$exe" | cut -d' ' -f1) == $(cat version) ]]
name=$step
bank=$((step/5000))
if [[ -e holdout.txt ]]; then
    name=holdout
    step=$((step-5000))
    bank=2047
fi
"$exe" rnn independent none 1 3 1 0 1199 --side 4 --max-message 16 --max-time 64 \
    --counts --balanced-partners --streams trial --reinstruct 1 --eval-bank "$bank" \
    --grid-resume "$step.state" --trace-final --curve "$step" > trace.log
diff -u <(grep '^eval ' "$name.txt") <(grep '^eval ' trace.log)
awk '$1=="trace" && $3!=$4 && $7==0' trace.log > normal.log
[[ $(wc -l < normal.log) == 7200 ]]
python3 ../../full_log.py trace.log 1199.csv
