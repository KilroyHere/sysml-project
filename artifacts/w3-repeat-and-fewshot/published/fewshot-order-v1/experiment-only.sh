salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 --gpus-per-node=4 -t 02:30:00 -J w3-fewshot srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash stage-runtime.sh experiment
