#!/bin/bash
set -eu
cd "/pscratch/sd/s/sj945/w3-router/fewshot-order-v1"
salloc -A m4999_g -q shared_interactive -C 'gpu&hbm40g' -N1 -n1 -c32 --gpus-per-node=1 -t 01:00:00 -J w3-hi srun -N1 -n1 -c32 --gpus-per-node=1 --cpu-bind=none bash stage-runtime.sh hi
salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 --gpus-per-node=4 -t 02:30:00 -J w3-fewshot srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash stage-runtime.sh experiment
