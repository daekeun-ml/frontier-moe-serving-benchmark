"""K-EXAONE 2.0 (NVFP4) vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

이 모델은 다른 5개와 추론 모드 규약이 다릅니다. 모델 README 권고:
  - temperature=1.0, top_p=0.95
  - enable_thinking이 기본 True. 비추론 모드는 명시적으로 False로 꺼야 합니다.
  - preserve_thinking: 이 모델 고유 옵션. 이전 턴의 reasoning_content를 다음
    턴까지 유지합니다. 에이전트나 장기 실행 작업에는 True를 권합니다.
"""

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "k-exaone-2.0-nvfp4"

# README 권고 샘플링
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

    # 기본값이 thinking=True입니다. 다른 모델들과 반대로 끄는 쪽을 명시해야 합니다.
    run("thinking (기본값)", easy)
    run("non-think", easy, enable_thinking=False)

    run("한국어 장문", "소수가 무한히 많다는 것을 증명해봐.", max_tokens=2000)

    # preserve_thinking: 이 모델 고유. 멀티턴에서 이전 추론을 유지합니다.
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
    # 어시스턴트 응답을 히스토리에 넣을 때 reasoning_content도 함께 보내면
    # 다음 턴이 이전 추론을 이어받습니다(preserve_thinking=True의 의도).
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
