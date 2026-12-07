#!/bin/bash
# Usage: launch.sh FACTOR   (4 or 8). One 4x A100-80GB node, interactive QOS, 4 h limit.
set -euo pipefail
factor=$1
campaign=$SCRATCH/w3-router/repeat3k-qwen/expanded
export VLLM_ENGINE_READY_TIMEOUT_S=2400 W3_REPEAT=$factor W3_STREAM=$campaign/w3_repeat$factor.jsonl
cd "$campaign"
exec salloc -A m4999_g -q interactive -C "gpu&hbm80g" -N1 -n1 -c128 --gpus-per-node=4 -t 04:00:00 \
    -J "ap-q14-r$factor" \
    srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash "$campaign/qwen14/one.sh" qsub14
