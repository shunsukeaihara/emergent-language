#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=${ROOT:-raw}
bin=../v2.0/build/experiment
if [[ $1 == init ]]; then
 mkdir -p "$root"
 test ! -e "$root/plan"
 bash plan.sh > "$root/plan"
 (git rev-parse HEAD; uname -smr; g++ -dumpfullversion; python3 --version; bash --version | head -1) > "$root/version"
 sha256sum "$bin" > "$root/hash"
 exit
fi
sha256sum -c "$root/hash" >/dev/null
id=$2
dir=$root/$id
mkdir -p "$dir"
exec 9>"$dir/lock"
flock -n 9
read -r seed n role x critic clip < <(sed -n "${id}p" "$root/plan")
if [[ $1 == smoke ]]; then seed=1798; fi
cmd=("$bin" stability --seed "$seed" --people "$n" --role "$role" --explore "$x" --critic "$critic" --clip "$clip" --cap 100 --low 1 --high 2 --period 20000 --smoothing 0.01 --rate 0.016666666666666666)
invoke(){
 local start=$1 end=$2 bank=$3 out=$dir/$4 resume=-
 if ((start)); then resume=$dir/$start.bin; fi
 test ! -e "$out.txt"
 local args=("${cmd[@]}" --start "$start" --end "$end" --bank "$bank" --resume "$resume" --output "$out")
 (date -u; df -k .; printf '%q ' "${args[@]}"; echo) >>"$dir/history"
 (ulimit -t 900; ulimit -v 2097152; "${args[@]}") >"$out.tmp"
 if ((end>start));then zstd -q -f --rm "$out.first";fi
 if ((bank));then zstd -q -f --rm "$out.trace";fi
 mv "$out.tmp" "$out.txt"
}
if [[ $1 == smoke ]]; then
 invoke 0 32 "$3" 32
 invoke 0 16 0 16
 invoke 16 32 0 split
 cmp "$dir/32.bin" "$dir/split.bin"
 exit
fi
test "$1" = run
while true;do
 read -r state step bank < <(python3 status.py "$root" "$id")
 echo "$id $state $step $bank"
 case $state in
 train) invoke "$step" "$((step+5000))" "$bank" "$((step+5000))";;
 confirm|analyze) invoke "$step" "$step" "$bank" "$state-$step";;
 *) break;;
 esac
done
