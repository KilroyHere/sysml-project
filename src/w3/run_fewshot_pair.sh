#!/bin/bash
# Execute inside one four-A100 Slurm allocation. Each invocation restarts all servers.
set -euo pipefail
export W3_VARIANT=cpuformat W3_FEWSHOT_BANK="$SCRATCH/w3-router/repeat-20261202/fewshot_examples.jsonl"
base="$SCRATCH/w3-router"
root="$(dirname "$W3_CODE")"
python="$SCRATCH/envs/dbkv-env/bin/python"
if [[ -n ${W3_RUNTIME_ARCHIVE:-} ]]; then
    runtime=$(mktemp -d /tmp/w3-runtime.XXXXXXXX)
    trap 'rm -rf "$runtime"' EXIT
    echo "$(date -Is) staging runtime on $(hostname)"
    zstd -dc "$W3_RUNTIME_ARCHIVE" | tar -C "$runtime" -xf -
    export W3_RUNTIME_ENV="$runtime/dbkv-env"
    python="$W3_RUNTIME_ENV/bin/python"
    "$python" -c 'import sys, torch, vllm; print(sys.prefix, torch.__version__, vllm.__version__, torch.cuda.device_count(), flush=True); assert torch.cuda.device_count() == 4'
fi
run_arm() {
    export W3_FEWSHOT_CONTENT="$1" W3_FEWSHOT_ORDER="$2"
    export W3_FEWSHOT_PLAN="$root/pilot-$1.json"
    echo "$(date -Is) starting $1 $2"
    bash "$W3_CODE/run_node.sbatch"
}
run_arm truncated similarity
run_arm truncated canonical
"$python" "$W3_CODE/compare_fewshot.py" "$base/traces/$SLURM_JOB_ID-truncated-similarity" "$base/traces/$SLURM_JOB_ID-truncated-canonical"
