"""OpenAI-compatible client example for the Ring-2.6-1T vLLM server.

Start the server with uv/serve.sh or docker/serve.sh, then run:
    uv run --with openai python3 client_example.py

Ring-2.6-1T is a thinking-only model. It has no switch to toggle reasoning and
always emits a <think>...</think> trace before the answer. Control depth with
reasoning_effort in chat_template_kwargs (low, medium, or high; default high).

reasoning_content is not separated by default. The recipe leaves features
empty and does not configure --reasoning-parser, so <think> tags remain in
content. split_thinking() below separates them. Start the server with
REASONING_PARSER=<name> to test parser-based separation.
"""

from __future__ import annotations

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
MODEL = "ring-2.6-1t"


def split_thinking(text: str) -> tuple[str, str]:
    """Split embedded <think>...</think> content into reasoning and final answer."""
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
        # Recipe-recommended value.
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

    # reasoning_effort defaults to high.
    run("default (effort=high)", easy)

    # Lower effort shortens the <think> trace.
    run("effort=low", easy, chat_template_kwargs={"reasoning_effort": "low"})

    run(
        "effort=high (hard)",
        "소수가 무한히 많다는 것을 증명해봐.",
        max_tokens=2000,
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    # The recipe has no tool_calling entry, so the server has no tool parser.
    # vLLM explicitly rejects tools in this configuration:
    #   HTTP 400 — "auto" tool choice requires --enable-auto-tool-choice and
    #              --tool-call-parser to be set
    # vLLM 0.26.0 also has no Ring/Bailing-specific parser. The installed list
    # includes inkling, glm47_moe, and deepseekv4_engine, but no ring/bailing
    # entry. This matches the empty tool_calling recipe field. Generic parsers
    # such as hermes or pythonic may be testable, but compatibility with Ring's
    # output format has not been validated.
    print("\n=== tool-calling ===")
    print("생략: 레시피가 tool-call 파서를 지정하지 않습니다")
    print("      (파서 없이 tools를 보내면 HTTP 400: "
          '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser)')
