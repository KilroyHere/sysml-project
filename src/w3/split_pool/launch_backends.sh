# Sourced inside the frozen W3 launcher, which owns all process groups.
physical_urls=()
for i in 0 1 2 3; do
    port=$((9120+i))
    physical_urls+=("http://127.0.0.1:$port")
    urls+=("http://127.0.0.1:9110/$i")
    weight=$model; backend_model=Qwen/Qwen3-8B; parser=qwen3; tool_parser=hermes
    layout=${W3_QWEN_PUBLIC_LAYOUTS:-${D:-.}/qformat.json}
    extra=()
    if [[ $W3_POOL == mixed && $i -ge 2 ]]; then
        weight=${W3_GRANITE_MODEL_PATH:-$(cat "$D/model.path")}; backend_model=ibm-granite/granite-4.2-8b
        parser=granite_thinking_parser; tool_parser=qwen3_coder; layout=${W3_GRANITE_PUBLIC_LAYOUTS:-${D:-.}/gformat.json}
    fi
    if [[ $W3_POOL == pd22 ]]; then
        role=kv_producer; [[ $i -lt 2 ]] || role=kv_consumer
        extra+=(--kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"engine_id\":\"w3-$SLURM_JOB_ID-$i\",\"kv_load_failure_policy\":\"fail\"}")
    fi
    printf '%s\t%s\t%s\t%s\n' "$i" "${gpus[i]}" "$port" "$backend_model" >> "$out/workers.tsv"
    CUDA_VISIBLE_DEVICES=${gpus[i]} W3_PUBLIC_LAYOUTS="$layout" W3_WORKER=$i \
        VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=$((5650+i)) \
        setsid "$VIRTUAL_ENV/bin/python" "$VIRTUAL_ENV/bin/vllm" serve "$weight" \
        --served-model-name "$backend_model" --port "$port" --host 127.0.0.1 --tensor-parallel-size 1 \
        --max-model-len 32768 --gpu-memory-utilization 0.90 --seed 0 --enable-prefix-caching \
        --enable-per-request-metrics --enable-prompt-tokens-details --enable-auto-tool-choice \
        --reasoning-parser "$parser" --tool-call-parser "$tool_parser" --no-async-scheduling \
        "${extra[@]}" > "$out/server-$i.log" 2>&1 &
    pids+=("$!")
done
setsid python "$out/proxy.py" >"$out/proxy.log" 2>&1 &
pids+=("$!")

