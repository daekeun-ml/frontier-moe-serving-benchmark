"""OpenAI-compatible client example for the MiMo-V2.5-Pro vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

MiMo enables reasoning through enable_thinking in chat_template_kwargs. The
recipe says: "Set enable_thinking: false (or omit the kwargs) to disable
thinking mode." GLM-5.2 enables thinking by default and uses enable_thinking to
turn it off; MiMo requires the flag to turn it on.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "mimo-v2.5-pro"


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
    content = msg.content or ""
    print("content  :", content[:300] + ("..." if len(content) > 300 else ""))
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    easy = "17 * 19는 얼마야? 최종 정수만 답해."

    # Non-think: omitting kwargs disables thinking, measured at nine tokens.
    run("non-think", easy)

    # Thinking used 17 tokens for the easy question and hundreds for harder
    # problems; the example below measured 776 tokens.
    run("thinking (easy)", easy, chat_template_kwargs={"enable_thinking": True})
    run(
        "thinking (hard)",
        "소수가 무한히 많다는 것을 증명해봐.",
        max_tokens=2000,
        chat_template_kwargs={"enable_thinking": True},
    )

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
    )
    print("finish_reason:", resp.choices[0].finish_reason)
    print("tool_calls   :", resp.choices[0].message.tool_calls)
