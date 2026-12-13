#!/bin/bash
# One index or one site-approved contiguous range per call.
set -eu
stage=$1
id=${2:-single}
case "$stage" in
    canary) test ! -e raw/canary.json ;;
    signals|calibration|inference)
        case "$stage" in
            signals) prev=canary ;;
            calibration) prev=signals ;;
            inference) prev=calibration ;;
        esac
        test -s "raw/$prev.ok"
        [[ "$id" =~ ^[1-9][0-9]*(-[1-9][0-9]*)?$ ]]
        first=${id%-*}
        last=${id#*-}
        mapfile -t keys < "sol/$stage.txt"
        (( first <= last && last <= ${#keys[@]} ))
        for ((i=first;i<=last;i++)); do
            key=${keys[i-1]}
            test ! -e "raw/$key.npz"
            test ! -e "raw/$key.lock"
            test ! -e "raw/requests/$key.request"
        done
        ;;
    seal-signals|seal-calibration|seal-inference)
        test ! -e "raw/${stage#seal-}.ok"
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
    seal-*) sbatch operator/worker.sh "$stage" > "$record/job" ;;
    *) sbatch -a "$id" operator/worker.sh "$stage" > "$record/job" ;;
esac
cat "$record/job"
