#!/bin/bash
set -euo pipefail
cd "/pscratch/sd/s/sj945/w3-router/fewshot-order-v1"
if [[ $1 == experiment ]] && mkdir -m 700 /tmp/w3-qwen.obaKmXYr 2>/dev/null; then
    localdir=/tmp/w3-qwen.obaKmXYr
else
    localdir=$(mktemp -d /tmp/w3-qwen.XXXXXXXX)
fi
trap 'rm -rf -- "$localdir"' EXIT
mkdir "$localdir/overlay"
tar -xzf imports-62465497.tgz -C "$localdir/overlay"
zstd -dc partial-env-latest.zst | tar -C "$localdir" -xf -
export W3_RUNTIME_ENV="$localdir/dbkv-env"
export PYTHONPATH="$localdir/overlay${PYTHONPATH:+:$PYTHONPATH}"
export W3_CODE="/pscratch/sd/s/sj945/w3-router/fewshot-k3-fOiyZijm/code-timeout90-CveS4FUl"
export W3_AGENT_SQL_TIMEOUT_S=90
src="$SCRATCH/envs/dbkv-env/lib/python3.11/site-packages"
dst="$W3_RUNTIME_ENV/lib/python3.11/site-packages"
echo "$(date -Is) preparing runtime on $(hostname)"
/usr/bin/python3.11 repair-runtime.py "$src" "$dst"
export W3_FEWSHOT_K=3 W3_FEWSHOT_CONTENT=truncated W3_FEWSHOT_ORDER=canonical W3_VARIANT=cpuformat
export W3_FEWSHOT_BANK="/pscratch/sd/s/sj945/w3-router/repeat-20261202/fewshot_examples.jsonl" W3_FEWSHOT_PLAN="/pscratch/sd/s/sj945/w3-router/fewshot-order-v1/pilot-truncated.json"
export W3_DEMO_LAYOUTS="/pscratch/sd/s/sj945/w3-router/fewshot-k3-fOiyZijm/token-layouts.json"
for mode in substitute; do
    export W3_DEMO_POLICY="$mode" W3_DEMO_IPC="$localdir/$mode"
    mkdir -m 700 "$W3_DEMO_IPC"
    echo "$(date -Is) starting $mode"
    bash "$W3_CODE/run_node.sbatch"
    out="$SCRATCH/w3-router/traces/$SLURM_JOB_ID-truncated-canonical-$mode"
    /usr/bin/python3.11 "/pscratch/sd/s/sj945/w3-router/fewshot-k3-fOiyZijm/verify-policy.py" "$out" "$mode"
done
