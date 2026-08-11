"""NVIDIA Nemotron-3-Ultra-550B (BF16) vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

Nemotron-3-Ultra는 hybrid Transformer-Mamba MoE입니다. 서버에는 레시피가 지정한
--reasoning-parser nemotron_v3와 --tool-call-parser qwen3_coder가 붙어 있습니다
(Nemotron 전용 tool 파서가 없어 qwen3_coder를 재사용합니다).
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "nemotron-3-ultra"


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
    if msg.reasoning_content:
        print("reasoning:", msg.reasoning_content[:150])
    content = msg.content or ""
    print("content  :", content[:250] + ("..." if len(content) > 250 else ""))
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    # 실측 31 토큰. 다른 모델(2~9 토큰)보다 기본 응답이 조금 깁니다.
    run("default", "17 * 19는 얼마야? 최종 정수만 답해.")

    run("hard", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # Tool calling — 실측 통과.
    # 참고: 도시명을 "Seoul"로 영문 변환해서 넘기는 경우가 있었습니다(모델 판단).
    # 한국어 인자를 그대로 받아야 하면 스키마 description에 명시하세요.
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
