"""OpenAI-compatible client example for the K-EXAONE 2.0 (NVFP4) vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

This model uses different reasoning controls from the other five. The model
README recommends:
  - temperature=1.0, top_p=0.95
  - enable_thinking defaults to True. Set it to False explicitly for
    non-thinking mode.
  - preserve_thinking is model-specific. It carries reasoning_content from
    earlier turns into the next turn and is recommended for agents and
    long-running tasks.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "k-exaone-2.0-nvfp4"

# Sampling values recommended by the README.
TEMPERATURE = 1.0
TOP_P = 0.95


def run(label: str, question: str, max_tokens: int = 4096, **kwargs: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        extra_body={"chat_template_kwargs": kwargs} if kwargs else None,
    )
    msg = resp.choices[0].message
    if getattr(msg, "reasoning_content", None):
        print("reasoning:", msg.reasoning_content[:150])
    content = msg.content or ""
    print("content  :", content[:250] + ("..." if len(content) > 250 else ""))
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    easy = "17 * 19는 얼마야? 최종 정수만 답해."

    # Thinking defaults to True; unlike other models, disabling it is explicit.
    run("thinking (기본값)", easy)
    run("non-think", easy, enable_thinking=False)

    run("한국어 장문", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # preserve_thinking is model-specific and retains reasoning across turns.
    print("\n=== preserve_thinking 멀티턴 ===")
    history = [{"role": "user", "content": "1부터 10까지 합은?"}]
    resp = client.chat.completions.create(
        model=MODEL,
        messages=history,
        max_tokens=1024,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
    )
    first = resp.choices[0].message
    print("1턴:", (first.content or "")[:120])
    # Include reasoning_content when adding the assistant response to history
    # so the next turn can continue the prior reasoning.
    entry: dict = {"role": "assistant", "content": first.content or ""}
    if getattr(first, "reasoning_content", None):
        entry["reasoning_content"] = first.reasoning_content
    history.append(entry)
    history.append({"role": "user", "content": "그럼 100까지는?"})
    resp2 = client.chat.completions.create(
        model=MODEL,
        messages=history,
        max_tokens=1024,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
    )
    print("2턴:", (resp2.choices[0].message.content or "")[:120])

    # Tool calling (--tool-call-parser qwen3_xml)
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
        temperature=TEMPERATURE,
        top_p=TOP_P,
        tools=tools,
    )
    print("finish_reason:", resp.choices[0].finish_reason)
    print("tool_calls   :", resp.choices[0].message.tool_calls)
