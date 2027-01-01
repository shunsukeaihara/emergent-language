#!/usr/bin/env bash
# Start or resume from the most recent complete checkpoint.
# With no arguments, use the original inspection run. Otherwise pass exe reader seed limit.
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
mkdir -p "$dir"
cd "$dir"
if [[ ! -e version ]]; then
    git rev-parse HEAD > environment
    sha256sum "$exe" | cut -d' ' -f1 > version
fi
[[ $(sha256sum "$exe" | cut -d' ' -f1) == $(cat version) ]]
while true; do
    read -r start decision < <(python3 "$root/precision.py" "${track[@]}")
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
    (ulimit -t 900 && ulimit -v 2097152 && exec "$exe" rnn "$reader" none 1 3 1 0 "$seed" \
        --side 4 --max-message 16 --max-time "$limit" --counts --balanced-partners --streams trial \
        --reinstruct 1 "${opts[@]}" --curve "$step") > "$name.partial" 2>"$name.err"
    [[ ! -s "$name.err" ]]
    mv "$name.partial" "$name.txt"
    echo "Completed $name"
done
bash "$root/record_trace.sh" "$exe" "${track[@]}"
