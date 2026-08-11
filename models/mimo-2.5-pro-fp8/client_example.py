"""MiMo-V2.5-Pro vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

MiMo는 추론 모드를 chat_template_kwargs의 enable_thinking으로 켭니다
(레시피 문서: "Set enable_thinking: false (or omit the kwargs) to disable
thinking mode"). GLM-5.2는 기본이 켜짐이고 enable_thinking으로 끄는 방식인데,
MiMo는 반대로 명시해야 켜집니다.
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

    # Non-think — kwargs를 생략하면 thinking이 꺼집니다. 실측 9 토큰.
    run("non-think", easy)

    # Thinking — 실측: 쉬운 문제는 17 토큰으로 짧게 끝내고,
    # 어려운 문제에서는 수백 토큰을 씁니다(아래 예시는 776 토큰).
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
