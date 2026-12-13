#!/bin/bash
# One index or one site-approved contiguous range per call.
set -eu
stage=$1
id=${2:-single}
case "$stage" in
    canary)
        test ! -e raw/canary.json
        ;;
    shards)
        test -s raw/canary.ok
        [[ "$id" =~ ^[1-9][0-9]*(-[1-9][0-9]*)?$ ]]
        first=${id%-*}
        last=${id#*-}
        mapfile -t keys < "sol/shards.txt"
        (( first <= last && last <= ${#keys[@]} ))
        for ((i=first;i<=last;i++)); do
            key=${keys[i-1]}
            test ! -e "raw/sol_prod/shards/shard_${key}.npz"
            test ! -e "raw/sol_prod/shards/shard_${key}.lock"
            test ! -e "raw/requests/${key}.request"
        done
        ;;
    seal-shards)
        test -s raw/canary.ok
        test ! -e raw/shards.ok
        ;;
    *) exit 2 ;;
esac
mkdir -p raw/requests
if [[ "$stage" == canary || "$stage" == seal-* ]]; then
    test "$id" = single
fi
record="raw/requests/$stage-$id"
mkdir "$record"
if [[ "$id" != single ]]; then
    set -C
    for ((i=first;i<=last;i++)); do
        echo "$record" > "raw/requests/${keys[i-1]}.request"
    done
fi
case "$stage" in
    canary) sbatch operator/canary.sh > "$record/job" ;;
    seal-shards) sbatch operator/worker.sh "$stage" > "$record/job" ;;
    shards) sbatch -a "$id" operator/worker.sh "$stage" > "$record/job" ;;
esac
cat "$record/job"
