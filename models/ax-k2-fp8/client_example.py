"""OpenAI-compatible client example for the A.X K2 (FP8) vLLM server.

Start the server with uv/serve.sh, then run:
    uv run --with openai python3 client_example.py

Thinking mode is selected per request. According to the model card:
  - Set enable_thinking in chat_template_kwargs for each call.
  - When the server uses --reasoning-parser deepseek_v3, reasoning traces are
    returned separately in the reasoning_content field.
  - </think> is an ordinary token rather than a special token, so it remains
    after decoding.

Measured on 2026-08-10 with vLLM 0.26.0: enable_thinking clearly changes the
prompt (129 versus 318 tokens for the same question), but reasoning_content is
not always populated. The chat template appends <think> to the prompt. Output
is separated when the model emits reasoning and closes it with </think>, but
not when the model starts with the answer. The parser itself correctly splits
output that contains </think>. Clients should therefore also handle a missing
reasoning_content field.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "ax-k2-fp8"

# Values from generation_config.json.
TEMPERATURE = 0.6
TOP_P = 0.95


def run(label: str, question: str, max_tokens: int = 4096, **kwargs: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        **kwargs,
    )
    msg = resp.choices[0].message
    content = msg.content or ""
    # The deepseek_v3 parser returns reasoning traces in a separate field.
    reasoning = getattr(msg, "reasoning_content", None)
    # If parsing fails, </think> remains in content; see the module docstring.
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        content = content.lstrip("\n")
    if reasoning:
        print(f"[추론 {len(reasoning)}자] {reasoning[:200]}...")
    print(f"[답변] {content}")
    print(f"[토큰] prompt={resp.usage.prompt_tokens} completion={resp.usage.completion_tokens}")


# 1) Non-thinking mode: short, fast responses.
run(
    "non-thinking",
    "대한민국의 수도는?",
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# 2) Thinking mode: multi-step problems.
run(
    "thinking",
    "17 x 19를 계산하고 검산 과정을 보여줘.",
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)

# 3) Tool calling (the server must use --tool-call-parser hermes).
print("\n=== tool calling ===")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "도시의 현재 날씨를 조회합니다",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "도시 이름"}},
                "required": ["city"],
            },
        },
    }
]
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "서울 날씨 알려줘"}],
    tools=tools,
    tool_choice="auto",
    max_tokens=512,
    temperature=TEMPERATURE,
    top_p=TOP_P,
)
calls = resp.choices[0].message.tool_calls
if calls:
    for c in calls:
        print(f"[호출] {c.function.name}({c.function.arguments})")
else:
    print(f"[호출 없음] {resp.choices[0].message.content}")
