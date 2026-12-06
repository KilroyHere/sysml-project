#!/bin/bash
set -euo pipefail
cd "$SCRATCH/w3-router/repeat3k-qwen/expanded"
r="$SCRATCH/w3-router"
export PYTHONPATH=/global/cfs/cdirs/m4999/team19/ap2568/dbkv/harness/w3
"$SCRATCH/envs/dbkv-env/bin/python" expanded.py
for factor in 2 4 8; do
    "$r/cpu-router/env/bin/python" "$r/reasoning-p2P1gI7Z/qsub40/fewshot.py" --bank "$r/repeat-20261202/fewshot_examples.jsonl" --model "$r/cpu-router/model" --stream "w3_repeat$factor.jsonl" --out "plan$factor.json" --n 3000 --content truncated
done

