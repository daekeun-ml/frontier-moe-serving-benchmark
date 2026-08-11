"""Ring-2.6-1T vLLM 서버용 OpenAI 호환 클라이언트 예제.

먼저 uv/serve.sh 또는 docker/serve.sh로 서버를 띄운 뒤 실행:
    uv run --with openai python3 client_example.py

Ring-2.6-1T는 thinking 전용 모델입니다. 다른 모델들처럼 추론 모드를 켜고 끄는
스위치가 없고, 항상 <think>...</think> 트레이스를 낸 뒤 답을 씁니다.
깊이는 chat_template_kwargs의 reasoning_effort(low/medium/high, 기본 high)로 조절합니다.

⚠️ reasoning_content가 분리되지 않습니다. 레시피의 features가 비어 있어
--reasoning-parser를 붙이지 않는 것이 기본 구성이고, 그 결과 <think> 태그가
content에 그대로 들어옵니다. 아래 split_thinking()이 그것을 나눕니다.
분리해서 받고 싶으면 서버를 REASONING_PARSER=<이름>으로 띄워보세요.
"""

from __future__ import annotations

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "ring-2.6-1t"


def split_thinking(text: str) -> tuple[str, str]:
    """content에 섞여 오는 <think>...</think>를 (추론, 최종답)으로 분리합니다."""
    if "</think>" not in text:
        return "", text
    head, _, tail = text.partition("</think>")
    return head.replace("<think>", "").strip(), tail.strip()


def run(label: str, question: str, max_tokens: int = 4096, **extra_body: object) -> None:
    print(f"\n=== {label} ===")
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
        # 레시피 권장값
        temperature=0.6,
        extra_body=extra_body or None,
    )
    reasoning, answer = split_thinking(resp.choices[0].message.content or "")
    if reasoning:
        print(f"reasoning: {len(reasoning)}자 — {reasoning[:120]!r}...")
    print("answer   :", answer[:200] or "(비어 있음)")
    print("completion_tokens:", resp.usage.completion_tokens)


if __name__ == "__main__":
    easy = "17 * 19는 얼마야? 최종 정수만 답해."

    # reasoning_effort 기본값은 high입니다.
    run("default (effort=high)", easy)

    # 깊이를 낮추면 <think> 트레이스가 짧아집니다.
    run("effort=low", easy, chat_template_kwargs={"reasoning_effort": "low"})

    run(
        "effort=high (hard)",
        "소수가 무한히 많다는 것을 증명해봐.",
        max_tokens=2000,
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    # Tool calling: 레시피에 tool_calling 항목이 없어 서버에 파서를 붙이지 않았습니다.
    # 그 상태에서 tools를 보내면 vLLM이 명시적으로 거부합니다(실측):
    #   HTTP 400 — "auto" tool choice requires --enable-auto-tool-choice and
    #              --tool-call-parser to be set
    # 그리고 vLLM 0.26.0에는 Ring/Bailing 전용 파서가 없습니다(설치된 파서 목록을
    # 확인했습니다: inkling, glm47_moe, deepseekv4_engine 등은 있으나 ring/bailing 없음).
    # 레시피가 tool_calling 항목을 비워둔 것과 일치합니다. 범용 파서(hermes, pythonic)로
    # 시도해볼 수는 있지만 Ring의 출력 형식과 맞는지는 검증되지 않았습니다.
    print("\n=== tool-calling ===")
    print("생략: 레시피가 tool-call 파서를 지정하지 않습니다")
    print("      (파서 없이 tools를 보내면 HTTP 400: "
          '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser)')
