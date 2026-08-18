"""OpenAI-compatible client example for the GLM-5.2-FP8 vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

GLM-5.2 uses reasoning_effort like DeepSeek-V4, but its disable switch is named
enable_thinking. Thinking is enabled by default, and an omitted effort is
interpreted as max.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "glm-5.2-fp8"

QUESTION = "17 * 19는 얼마야? 최종 정수만 답해."


def run(label: str, **extra_body: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        max_tokens=4096,
        temperature=1,
        extra_body=extra_body or None,
    )
    msg = resp.choices[0].message
    print("content  :", msg.content)
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    # Non-think: answer directly without chain of thought, measured at three tokens.
    run("non-think", chat_template_kwargs={"enable_thinking": False})

    # Think High: balances reasoning depth and latency, measured at 69 tokens.
    run("think-high", chat_template_kwargs={"reasoning_effort": "high"})

    # Think Max is the default when reasoning_effort is omitted.
    # It uses the most tokens, so leave sufficient max_tokens headroom.
    # run("think-max")

    # Tool calling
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
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    print("finish_reason:", resp.choices[0].finish_reason)
    print("tool_calls   :", resp.choices[0].message.tool_calls)
