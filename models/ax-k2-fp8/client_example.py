"""A.X K2 (FP8) vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

thinking 모드가 요청 단위로 갈립니다. 모델 카드 기준:
  - chat_template_kwargs의 enable_thinking으로 per-call 선택
  - 서버가 --reasoning-parser deepseek_v3로 떠 있으면 추론 흔적이
    reasoning_content 필드로 분리되어 옵니다
  - </think>는 특별 토큰이 아니라 일반 토큰이라 디코딩 후에도 남습니다

⚠️ 실측(2026-08-10, vLLM 0.26.0): enable_thinking은 프롬프트에 확실히 반영되지만
   (같은 질문에 129 → 318 토큰) reasoning_content가 항상 채워지지는 않습니다.
   chat template이 프롬프트 끝에 <think>를 미리 붙이는 구조라서, 모델이 추론을
   쓰고 </think>로 닫으면 분리되고 바로 답변부터 쓰면 분리되지 않습니다
   (파서 자체는 </think>가 있으면 정상 분리합니다. 직접 확인).
   그래서 reasoning_content가 없을 때도 동작하도록 짜는 편이 안전합니다.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "ax-k2-fp8"

# generation_config.json의 값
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
    # deepseek_v3 파서가 추론 흔적을 별도 필드로 넘깁니다.
    reasoning = getattr(msg, "reasoning_content", None)
    # 파서가 분리하지 못한 경우 </think>가 content에 남습니다(모듈 docstring 참고).
    if not reasoning and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        content = content.lstrip("\n")
    if reasoning:
        print(f"[추론 {len(reasoning)}자] {reasoning[:200]}...")
    print(f"[답변] {content}")
    print(f"[토큰] prompt={resp.usage.prompt_tokens} completion={resp.usage.completion_tokens}")


# 1) 비추론 모드: 짧고 빠른 응답
run(
    "non-thinking",
    "대한민국의 수도는?",
    max_tokens=256,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# 2) 추론 모드: 다단계 문제
run(
    "thinking",
    "17 x 19를 계산하고 검산 과정을 보여줘.",
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)

# 3) tool calling (서버가 --tool-call-parser hermes로 떠 있어야 합니다)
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
