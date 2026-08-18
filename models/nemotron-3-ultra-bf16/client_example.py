"""OpenAI-compatible client example for the Nemotron-3-Ultra-550B vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

Nemotron-3-Ultra is a hybrid Transformer-Mamba MoE. The server uses the
recipe-specified --reasoning-parser nemotron_v3 and --tool-call-parser
qwen3_coder. qwen3_coder is reused because no Nemotron-specific tool parser is
available.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "nemotron-3-ultra"


def run(label: str, question: str, max_tokens: int = 4096, **extra_body: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
        temperature=1,
        extra_body=extra_body or None,
    )
    msg = resp.choices[0].message
    if msg.reasoning_content:
        print("reasoning:", msg.reasoning_content[:150])
    content = msg.content or ""
    print("content  :", content[:250] + ("..." if len(content) > 250 else ""))
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    # Measured at 31 tokens, longer than the two-to-nine-token defaults elsewhere.
    run("default", "17 * 19는 얼마야? 최종 정수만 답해.")

    run("hard", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # Tool calling passed validation.
    # The model sometimes translated the city name to "Seoul" before passing it.
    # State the requirement in the schema description if arguments must remain Korean.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "주어진 도시의 현재 날씨를 반환",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    print("\n=== tool-calling ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "서울 날씨 어때?"}],
        max_tokens=2048,
        temperature=1,
        tools=tools,
    )
    print("finish_reason:", resp.choices[0].finish_reason)
    print("tool_calls   :", resp.choices[0].message.tool_calls)
