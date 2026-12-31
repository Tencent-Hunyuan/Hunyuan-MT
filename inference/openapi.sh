#!/bin/sh
set -eu

key=${VLLM_API_KEY:-}
case "$key" in *[!A-Za-z0-9_-]*) key='' ;; esac
if [ "${#key}" -lt 32 ]; then
    echo 'Set VLLM_API_KEY to the server token (32+ URL-safe characters).' >&2
    exit 1
fi
unset VLLM_API_KEY

# Read the header from stdin so the token is not visible in curl's arguments.
printf 'Authorization: Bearer %s\n' "$key" |
    curl -q --noproxy '*' --fail --silent --show-error --no-buffer \
    -H @- -H 'Content-Type: application/json' \
    http://127.0.0.1:8021/v1/chat/completions -d '{
"model": "hunyuan",
"messages": [
    {
        "role": "system",
        "content": [{"type": "text", "text": "You are a helpful assistant."}]
    },
    {
        "role": "user",
        "content": [{"type": "text", "text": "请按面积大小对四大洋进行排序，并给出面积最小的洋是哪一个？直接输出结果。"}]
    }
],
"max_tokens": 2048,
"stream": true,
"temperature":0.7,
"top_p": 0.6,
"top_k": 20,
"repetition_penalty": 1.05,
"stop_token_ids": [127960]
}'