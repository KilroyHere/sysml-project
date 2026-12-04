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
export W3_CODE="$PWD/code"
src="$SCRATCH/envs/dbkv-env/lib/python3.11/site-packages"
dst="$W3_RUNTIME_ENV/lib/python3.11/site-packages"
echo "$(date -Is) preparing runtime on $(hostname)"
/usr/bin/python3.11 repair-runtime.py "$src" "$dst"
if [[ $1 == hi ]]; then bash "$W3_CODE/qwen_hi.sh"; else bash "$W3_CODE/run_fewshot_pair.sh"; fi
