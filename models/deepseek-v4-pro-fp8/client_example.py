"""OpenAI-compatible client example for the DeepSeek-V4-Pro vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

V4-Pro exposes reasoning controls through chat_template_kwargs. Enable
thinking explicitly and select its depth with reasoning_effort. GLM-5.2 instead
uses enable_thinking to disable reasoning. The recipe recommends
temperature=1.0 and top_p=1.0.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "deepseek-v4-pro"

QUESTION = "17 * 19는 얼마야? 최종 정수만 답해."


def run(label: str, **extra_body: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": QUESTION}],
        max_tokens=4096,
        temperature=1,
        top_p=1,
        extra_body=extra_body or None,
    )
    print("content  :", resp.choices[0].message.content)
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    # Non-think: fast response, measured at two tokens.
    run("non-think")

    # Think High: explicit chain of thought, measured at 79 tokens.
    run("think-high", chat_template_kwargs={"thinking": True, "reasoning_effort": "high"})

    # Think Max requires --max-model-len 393216 or higher to avoid truncation.
    # The default serve.sh uses 131072.
    # run("think-max", chat_template_kwargs={"thinking": True, "reasoning_effort": "max"})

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
        top_p=1,
        tools=tools,
    )
    print("finish_reason:", resp.choices[0].finish_reason)
    print("tool_calls   :", resp.choices[0].message.tool_calls)
