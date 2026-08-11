"""GLM-5.2-FP8 vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

GLM-5.2의 추론 모드는 DeepSeek-V4와 같은 reasoning_effort 방식이지만,
비활성화 스위치 이름이 다릅니다(enable_thinking). thinking이 기본 on이고
effort는 명시하지 않으면 max로 해석됩니다.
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
    # Non-think — CoT 없이 바로 답합니다. 실측 3 토큰.
    run("non-think", chat_template_kwargs={"enable_thinking": False})

    # Think High — 깊이와 지연의 균형. 실측 69 토큰.
    run("think-high", chat_template_kwargs={"reasoning_effort": "high"})

    # Think Max — reasoning_effort를 생략하면 기본값이 max입니다.
    # 토큰을 가장 많이 쓰므로 max_tokens를 넉넉히 두세요.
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
