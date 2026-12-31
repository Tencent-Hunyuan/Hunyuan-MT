import argparse

import httpx
from openai import OpenAI

from secure_config import require_api_key


def main():
    with OpenAI(
        api_key=require_api_key(),
        base_url="http://127.0.0.1:8021/v1",
        http_client=httpx.Client(trust_env=False),
    ) as client:
        stream = client.chat.completions.create(
            model="hunyuan",
            messages=[{"role": "user", "content": "请按面积大小对四大洋进行排序，并给出面积最小的洋是哪一个？"}],
            stream=True,
            temperature=0.6,
            top_p=0.9,
            extra_body={"top_k": 20, "repetition_penalty": 1.05, "stop_token_ids": [127960]},
        )
        for chunk in stream:
            if not chunk.choices:  # The final chunk may only contain usage statistics.
                continue
            if content := chunk.choices[0].delta.content:
                print(content, end="", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Query the local hunyuan model using VLLM_API_KEY.").parse_args()
    main()

