"""OpenAI-compatible client example for the Inkling-NVFP4 vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

Inkling is natively multimodal (text, image, and audio input; text output), but
this example uses text only. The vision tower is initialized even for a
text-only server request, so the uv environment requires scipy. See the
pyproject.toml comments.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "inkling-nvfp4"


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
    if msg.reasoning_content:
        print("reasoning:", msg.reasoning_content[:150])
    print("content  :", content[:250] + ("..." if len(content) > 250 else ""))
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    easy = "17 * 19는 얼마야? 최종 정수만 답해."

    # Measured at 67 tokens with no kwargs; other models use two to nine.
    # Inkling tends to perform some reasoning even for short questions.
    run("default", easy)

    run(
        "reasoning_effort=high",
        easy,
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    run("hard", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # Tool calling passed validation with --tool-call-parser inkling.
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
