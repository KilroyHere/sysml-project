#!/bin/bash
set -euo pipefail
campaign="$SCRATCH/w3-router/repeat3k-qwen/expanded"
model=$1
case $model in
    8) arm=qsub40 ;;
    14) arm=qsub14 ;;
    *) exit 2 ;;
esac
for factor in 2 4 8; do
    export W3_REPEAT=$factor W3_STREAM="$campaign/w3_repeat$factor.jsonl"
    echo "Starting Qwen3-${model}B repeat $factor at $(date -Is)"
    srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash "$campaign/qwen$model/one.sh" "$arm"
    echo "Completed Qwen3-${model}B repeat $factor at $(date -Is)"
done

