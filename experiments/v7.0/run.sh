#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bin=../v2.0/build/experiment
mode=$1; shift
root=${ROOT:-raw}
mkdir -p "$root"
if [[ $mode == init ]];then
 test ! -e "$root/plan"
 bash plan.sh > "$root/plan"
 (git rev-parse HEAD; uname -smr; g++ -dumpfullversion; python3 --version; bash --version | head -1) > "$root/version"
 sha256sum "$bin" > "$root/hash"
 exit
fi
sha256sum -c "$root/hash" >/dev/null
id=$1
line=$(sed -n "${id}p" "$root/plan")
read -r phase seed pg w r n role gen solo motor speech ts ta stage aux separate <<< "$line"
dir=$root/$id
mkdir -p "$dir"
exec 9>"$dir/lock"
flock -n 9
if [[ $mode == smoke ]];then seed=1799;fi
cmd=("$bin" association --seed "$seed" --pg "$pg" --rule "$w" --reward "$r" --aggregate "$n" --role "$role" --generator "$gen" --solo "$solo" --motor "$motor" --speech "$speech" --ts "$ts" --ta "$ta" --stage "$stage" --aux "$aux" --separate "$separate")
invoke(){
 local start=$1 end=$2 bank=$3 trace=$4 label=$5 resume=-
 if ((start));then resume=$dir/$start.bin;fi
 local out=$dir/$label
 test ! -e "$out.txt"
 local args=("${cmd[@]}" --start "$start" --end "$end" --bank "$bank" --trace "$trace" --resume "$resume" --output "$out")
 (date -u; df -k .; printf '%q ' "${args[@]}";echo) >>"$dir/history"
 (ulimit -t 900; ulimit -v 2097152; "${args[@]}") > "$out.tmp"
 if ((trace));then gzip -1f "$out.trace";fi
 mv "$out.tmp" "$out.txt"
}
if [[ $mode == smoke ]];then
 invoke "$2" "$3" "$4" "$5" "$6"
 exit
fi
while :;do
 read -r state step bank < <(python3 ../v6.0/audit.py status "$root" "$id")
 echo "$id $state $step $bank"
 case $state in
 train) invoke "$step" "$((step+5000))" "$bank" 1 "$((step+5000))";;
 confirm|analyze) invoke "$step" "$step" "$bank" 1 "$state";;
 *) break;;
 esac
done
