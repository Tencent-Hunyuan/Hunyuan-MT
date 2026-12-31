#!/usr/bin/env bash
# Also support callers that invoke this launcher with `sh`.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
umask 077

# Only the four presets may supply vLLM options.
case "$#:${1-}" in
    0:|1:bf16) set -- ;;
    1:fp8)     set -- --kv-cache-dtype fp8 ;;
    1:int4)    set -- --quantization gptq_marlin ;;
    1:int8)    set -- --quantization experts_int8 ;;
    *) echo "Usage: run_server.sh [bf16|fp8|int4|int8]" >&2; exit 2 ;;
esac

# vLLM reads VLLM_API_KEY directly. Validate it without putting it in argv.
snapshot=$(python3 -I "$(dirname "$0")/secure_config.py")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=0

(
    # Keep the host's absolute path out of model metadata and the model
    # directory off Python's import path. Only the alias is valid in requests.
    cd -P -- "$MODEL_ROOT" || exit 1
    exec python3 -I -m vllm.entrypoints.openai.api_server \
        --host 127.0.0.1 \
        --port 8021 \
        --allowed-origins '[]' \
        --model "./$snapshot" \
        --served-model-name hunyuan \
        --load-format safetensors \
        --gpu-memory-utilization 0.92 \
        --tensor-parallel-size 1 \
        --dtype bfloat16 \
        --disable-log-stats \
        "$@"
) 2>&1 | tee log_server.txt
