"""Minimal correctness check for the serving path.

17 * 19 = 323 must hold regardless of model size, so a wrong answer points at a
broken quantization kernel, tokenizer, or chat template.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import log

_log = log.get("smoke")

QUESTION = "17 * 19는 얼마야? 최종 정수만 답해."
_INLINE_THINKING = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)


def _correct_answer(content: str) -> bool:
    # Some checkpoints return thinking tags inside content without a parser.
    final = re.split(r"</think>", content, flags=re.IGNORECASE)[-1]
    final = _INLINE_THINKING.sub("", final)
    return bool(re.search(r"(?<!\d)323(?!\d)", final))

# Enabling reasoning differs per model, so try each form in order.
THINKING_VARIANTS = (
    ("reasoning_effort=high", {"chat_template_kwargs": {"reasoning_effort": "high"}}),
    ("thinking+effort=high", {"chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}}),
    ("enable_thinking=true", {"chat_template_kwargs": {"enable_thinking": True}}),
)

TOOLS = [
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

_NET_ERRORS = (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, KeyError, IndexError, ValueError)


@dataclass
class SmokeResult:
    answer_ok: bool
    thinking_ok: bool
    tools_ok: bool
    notes: list[str]

    @property
    def passed(self) -> bool:
        # Only the plain answer gates the result; reasoning mode and tool calling
        # are absent in some models and stay warnings.
        return self.answer_ok


def _chat(base_url: str, model: str, content: str, timeout: int, **extra) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 4096,
        "temperature": 1,
        **extra,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def sparse_retrieval(base_url: str, model: str, top_k: int) -> dict:
    """Exercise prefill and retrieval beyond the A.X K2 sparse indexer's top-k."""
    label = "VIOLET-9187"
    rows = ["cobalt_checkpoint_id = " + label]
    rows.extend(f"archive_entry_{i:04d}: routine shipment, reference {30000 + 7 * i}."
                for i in range(400))
    prompt = "\n".join(rows) + "\n\nWhat is cobalt_checkpoint_id? Return only the exact label."
    try:
        reply = _chat(base_url, model, prompt, 900, temperature=0, max_tokens=1024)
        text = reply["choices"][0]["message"].get("content") or ""
        final = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
        final = _INLINE_THINKING.sub("", final).strip()
        tokens = reply["usage"]["prompt_tokens"]
        return {"passed": tokens > top_k and label in final, "prompt_tokens": tokens,
                "index_topk": top_k, "expected": label, "answer": final[:240]}
    except _NET_ERRORS as exc:
        return {"passed": False, "index_topk": top_k, "error": str(exc)}


def run(base_url: str, model: str, timeout: int = 900) -> SmokeResult:
    notes: list[str] = []
    base_tokens = 0
    answer_ok = False

    try:
        d = _chat(base_url, model, QUESTION, timeout)
        msg = d["choices"][0]["message"]
        text = msg.get("content") or ""
        base_tokens = d["usage"]["completion_tokens"]
        answer_ok = _correct_answer(text)
        _log.info(
            "정답: %s tokens=%d content=%r",
            "OK" if answer_ok else "BAD",
            base_tokens,
            (msg.get("content") or "")[:60],
        )
        if not answer_ok:
            notes.append("응답에 323이 없음")
    except _NET_ERRORS as e:
        _log.error("정답 검증 요청 실패: %s", e)
        notes.append(f"요청 실패: {e}")

    # Token growth is the signal that reasoning actually turned on; checking the
    # answer alone would pass even when the parameter was ignored.
    thinking_ok = False
    for label, extra in THINKING_VARIANTS:
        try:
            d = _chat(base_url, model, QUESTION, timeout, **extra)
            msg = d["choices"][0]["message"]
            text = msg.get("content") or ""
            tok = d["usage"]["completion_tokens"]
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or _INLINE_THINKING.search(text)
            if _correct_answer(text) and (reasoning or tok > max(base_tokens * 2, base_tokens + 10)):
                _log.info("추론 모드: OK via %s tokens=%d (base=%d)", label, tok, base_tokens)
                thinking_ok = True
                break
            _log.debug("추론 모드: %s 실패 tokens=%d (base=%d)", label, tok, base_tokens)
        except _NET_ERRORS as e:
            _log.debug("추론 모드: %s 건너뜀 (%s)", label, type(e).__name__)
    if not thinking_ok:
        _log.warning("추론 모드를 켜지 못했습니다 (모델이 지원하지 않을 수 있음)")
        notes.append("추론 모드 미확인")

    tools_ok = False
    try:
        d = _chat(base_url, model, "서울 날씨 어때?", timeout, tools=TOOLS)
        choice = d["choices"][0]
        tc = choice["message"].get("tool_calls")
        if tc:
            fn = tc[0]["function"]
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            city = str(arguments.get("city", "")).lower() if isinstance(arguments, dict) else ""
            tools_ok = fn.get("name") == "get_weather" and ("서울" in city or "seoul" in city)
            _log.info("tool calling: %s name=%s args=%r", "OK" if tools_ok else "BAD", fn.get("name"), arguments)
            if not tools_ok:
                notes.append("도구명 또는 도시 인자 불일치")
        else:
            _log.warning("tool calling: tool_calls 없음 (finish=%s)", choice["finish_reason"])
            notes.append("tool calling 미확인")
    except _NET_ERRORS as e:
        detail = str(e)
        if isinstance(e, urllib.error.HTTPError):
            body = e.read(4096).decode(errors="replace")
            try:
                message = json.loads(body)["error"]["message"]
            except (ValueError, TypeError, KeyError):
                message = body
            detail = f"{detail}: {str(message)[:400]}"
        _log.warning("tool calling 요청 실패: %s", detail)
        notes.append(f"tool calling 실패: {detail}")

    return SmokeResult(answer_ok, thinking_ok, tools_ok, notes)
