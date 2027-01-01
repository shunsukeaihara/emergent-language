#!/usr/bin/env bash
# Start or resume the inspection seed from the most recent complete checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
exe=$(realpath "${1:-../v2.0/build/experiment}")
mkdir -p raw/precision
cd raw/precision
if [[ ! -e version ]]; then
    git rev-parse HEAD > environment
    sha256sum "$exe" | cut -d' ' -f1 > version
fi
[[ $(sha256sum "$exe" | cut -d' ' -f1) == $(cat version) ]]
while true; do
    read -r start decision < <(python3 ../../precision.py)
    case "$decision" in
        continue) step=$((start+5000)); name=$step; bank=$((step/5000)) ;;
        reached) step=$start; name=holdout; bank=2047 ;;
        *) echo "$decision"; break ;;
    esac
    opts=(--eval-bank "$bank")
    if (( start )); then opts+=(--grid-resume "$start.state"); fi
    if [[ $name != holdout ]]; then opts+=(--grid-save "$step.state"); fi
    [[ ! -e "$name.txt" ]]
    if [[ -f "$name.state" ]]; then mv "$name.state" "$name.state.interrupted.$BASHPID"; fi
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn independent none 1 3 1 0 1199 \
        --side 4 --max-message 16 --max-time 64 --counts --balanced-partners --streams trial \
        --reinstruct 1 "${opts[@]}" --curve "$step") > "$name.partial" 2>"$name.err"
    [[ ! -s "$name.err" ]]
    mv "$name.partial" "$name.txt"
    echo "Completed $name"
done
bash ../../record_trace.sh "$exe"
