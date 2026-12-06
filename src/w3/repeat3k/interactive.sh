#!/bin/bash
set -euo pipefail
campaign="$SCRATCH/w3-router/repeat3k-qwen/expanded"
model=$1
case $model in
    8) arm=qsub40; memory=40 ;;
    14) arm=qsub14; memory=80 ;;
    *) exit 2 ;;
esac
cd "$campaign"
export VLLM_ENGINE_READY_TIMEOUT_S=2400
for factor in 2 4 8; do
    export W3_REPEAT=$factor W3_STREAM="$campaign/w3_repeat$factor.jsonl"
    while true; do
        log=$(mktemp "$campaign/allocation-q${model}-r${factor}.XXXXXX")
        if salloc -A m4999_g -q interactive -C "gpu&hbm${memory}g" -N1 -n1 -c128 \
        --gpus-per-node=4 -t 04:00:00 -J "i-q${model}-r${factor}" \
        srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash "$campaign/qwen$model/one.sh" "$arm" 2> "$log"; then
            break
        fi
        if grep -q 'QOSMaxSubmitJobPerUserLimit' "$log" && ! grep -q 'Granted job allocation' "$log"; then
            sleep 30
        else
            cat "$log" >&2
            exit 1
        fi
    done
done
