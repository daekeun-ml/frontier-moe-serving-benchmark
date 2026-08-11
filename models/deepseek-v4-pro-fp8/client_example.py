"""DeepSeek-V4-Pro vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

V4-Pro는 추론 제어를 chat_template_kwargs에 둡니다. thinking을 명시적으로 켜고
reasoning_effort로 깊이를 정하는 구조입니다(GLM-5.2는 enable_thinking으로 끄는 방식).
레시피 권장 샘플링은 temperature=1.0, top_p=1.0입니다.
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
    # Non-think — 빠른 응답. 실측 2 토큰.
    run("non-think")

    # Think High — 명시적 CoT. 실측 79 토큰.
    run("think-high", chat_template_kwargs={"thinking": True, "reasoning_effort": "high"})

    # Think Max — 최대 추론. 서버를 --max-model-len 393216 이상으로 띄워야
    # 잘림 없이 동작합니다(기본 serve.sh는 131072).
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
