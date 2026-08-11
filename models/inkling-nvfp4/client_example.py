"""Inkling-NVFP4 vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

Inkling은 네이티브 멀티모달(text/image/audio in, text out)이지만 이 예제는
텍스트만 씁니다. 서버가 텍스트만 받아도 vision tower가 초기화되므로
uv 환경에는 scipy가 필요합니다(pyproject.toml 주석 참고).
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

    # 실측: 아무 kwargs 없이도 67 토큰을 씁니다(다른 모델은 2~9 토큰).
    # Inkling은 짧은 질문에도 어느 정도 추론을 하는 편입니다.
    run("default", easy)

    run(
        "reasoning_effort=high",
        easy,
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    run("hard", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # Tool calling — 실측 통과 (--tool-call-parser inkling)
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
