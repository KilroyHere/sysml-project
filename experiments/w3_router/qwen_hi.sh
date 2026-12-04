#!/usr/bin/env bash
# Run inside the GPU allocation, before launching any experiment replicas.
set -euo pipefail
out="$SCRATCH/w3-router/traces/${SLURM_JOB_ID:?}-hi"
mkdir "$out"
export VIRTUAL_ENV="${W3_RUNTIME_ENV:-$SCRATCH/envs/dbkv-env}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
headers=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ ! -r "$headers/Python.h" ]]; then
    headers=/opt/cray/pe/python/3.11.7/include/python3.11
fi
[[ -r "$headers/Python.h" ]]
export CPATH="$headers${CPATH:+:$CPATH}"
export TRITON_CACHE_DIR="$SCRATCH/cache/triton" VLLM_CACHE_ROOT="$SCRATCH/cache/vllm"
export FLASHINFER_WORKSPACE_BASE="$SCRATCH/cache" TORCHINDUCTOR_CACHE_DIR="$SCRATCH/cache/inductor"
export VLLM_USE_V2_MODEL_RUNNER=0
model=$(cat "$SCRATCH/w3-router/agent-model.path")
visible=${CUDA_VISIBLE_DEVICES:-}
gpu=${visible%%,*}
if [[ -z "$gpu" ]]; then
    gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1p')
fi
[[ -n "$gpu" ]]
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1
export VLLM_PLUGINS="" PYTHONUNBUFFERED=1
port=9119
if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Smoke-test port already in use" >&2
    exit 1
fi
setsid "$VIRTUAL_ENV/bin/python" "$VIRTUAL_ENV/bin/vllm" serve "$model" --served-model-name Qwen/Qwen3-8B \
    --host 127.0.0.1 --port "$port" --max-model-len 2048 --enforce-eager > "$out/server.log" 2>&1 &
server=$!
cleanup() {
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
echo "$(date -Is) Qwen smoke server pid=$server GPU=$gpu"
deadline=$((SECONDS+1800))
until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$server" || { tail -25 "$out/server.log"; exit 1; }
    (( SECONDS < deadline )) || { echo "Smoke server startup timed out"; exit 1; }
    sleep 3
done
curl --fail-with-body --silent --show-error --max-time 120 \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":48,"chat_template_kwargs":{"enable_thinking":false}}' \
    "http://127.0.0.1:$port/v1/chat/completions" > "$out/reply.json"
python - "$out/reply.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    response = json.load(f)
reply = response["choices"][0]["message"]["content"]
if response["model"] != "Qwen/Qwen3-8B" or not isinstance(reply, str) or not reply.strip():
    raise ValueError("Qwen did not return a nonempty greeting")
print("Qwen3-8B replied:", reply, flush=True)
PY
