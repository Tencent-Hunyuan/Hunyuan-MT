: "${MODEL_PATH:?Set MODEL_PATH to the model served by vLLM}"
model_json=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$MODEL_PATH") || exit 1

curl http://localhost:8021/v1/chat/completions -H 'Content-Type: application/json' -d '{
"model": '"$model_json"',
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
