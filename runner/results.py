"""Load benchmark results, render markdown tables, and compare two runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import log
from .bench import BY_KEY as SCENARIO_BY_KEY
from .bench import SCENARIOS

_log = log.get("results")

# p95/p50 TTFT far above 1 means some requests waited on something other than
# model latency. The threshold is per scenario: with 4000-token inputs, chunked
# prefill batches several requests into the same step, so they legitimately
# share a first-token time and the spread widens (measured 6.2x on GLM-5.2,
# 1.6x on K-EXAONE). Short-input scenarios stay within 1.0-1.2x.
TTFT_SPREAD_LIMIT = 5.0
TTFT_SPREAD_LIMIT_LONG_INPUT = 10.0
LONG_INPUT_SCENARIOS = frozenset({"s4-summarize"})


@dataclass
class Result:
    scenario: str
    label: str
    data: dict

    def get(self, key: str) -> float | None:
        v = self.data.get(key)
        return float(v) if isinstance(v, (int, float)) else None

    @property
    def meta(self) -> dict:
        return self.data.get("runner_meta", {})

    @property
    def ttft_spread(self) -> float | None:
        p50, p95 = self.get("p50_ttft_ms"), self.get("p95_ttft_ms")
        return p95 / p50 if p50 and p95 else None

    @property
    def itl_tpot(self) -> float | None:
        """Tokens accepted per step. ~1.0 means speculative decoding is inactive."""
        itl, tpot = self.get("median_itl_ms"), self.get("median_tpot_ms")
        return itl / tpot if itl and tpot else None

    @property
    def ttfts_ms(self) -> list[float]:
        """Per-request TTFT in ms; empty when the run predates --save-detailed.

        vllm bench serve stores seconds in some versions and ms in others, so
        normalize on magnitude rather than trusting the unit.
        """
        raw = self.data.get("ttfts") or []
        return [v * 1000 if v < 100 else float(v) for v in raw if isinstance(v, (int, float))]

    def slow_requests(self, factor: float = 3.0) -> list[tuple[int, float]]:
        """Requests whose TTFT exceeds factor x the median, with their index."""
        vals = self.ttfts_ms
        if len(vals) < 4:
            return []
        ordered = sorted(vals)
        median = ordered[len(ordered) // 2]
        limit = median * factor
        return [(i, v) for i, v in enumerate(vals) if v > limit]


def load(result_dir: Path) -> list[Result]:
    rows: list[Result] = []
    for sc in SCENARIOS:
        path = result_dir / f"{sc.key}.json"
        if path.exists():
            rows.append(Result(sc.key, sc.label, json.loads(path.read_text())))
    return rows


def decoding_method(meta: dict) -> str | None:
    if method := meta.get("decoding_method"):
        return method
    args = meta.get("engine_args", [])
    if "--speculative-config" in args:
        return json.loads(args[args.index("--speculative-config") + 1])["method"]
    if meta.get("spec") == "off":
        return "off"
    env = meta.get("serve_env") or {}
    if "SPEC_DECODING" in env:
        return "mtp" if env["SPEC_DECODING"] == "1" else "off"
    if "NO_SPEC_DECODING" in env:
        return "off" if env["NO_SPEC_DECODING"] == "1" else "mtp"
    return None


def _fmt(v: object, digits: int = 2) -> str:
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    return "-" if v is None else str(v)


def suspects(rows: list[Result]) -> list[str]:
    """Flag results whose TTFT spread is too wide to trust the throughput.

    Median TPOT/ITL stay valid in these runs; only TTFT tail and throughput
    move, so the warning is scoped to those.
    """
    out = []
    for r in rows:
        spread = r.ttft_spread
        limit = (
            TTFT_SPREAD_LIMIT_LONG_INPUT
            if r.scenario in LONG_INPUT_SCENARIOS
            else TTFT_SPREAD_LIMIT
        )
        if not (spread and spread > limit):
            continue
        msg = (
            f"{r.scenario}: TTFT p95/p50 = {spread:.1f}배 "
            f"(p50={_fmt(r.get('p50_ttft_ms'))} p95={_fmt(r.get('p95_ttft_ms'))})"
        )
        slow = r.slow_requests()
        if slow:
            idx = ", ".join(f"#{i}({v:.0f}ms)" for i, v in slow[:5])
            msg += f"\n    느린 요청 {len(slow)}개: {idx}"
            # Quantify the damage instead of blanket-rejecting the throughput:
            # if the tail is a small share of duration, median TPOT still
            # explains the number and the run stays usable.
            share = max(v for _, v in slow) / 1000 / (r.get("duration") or 1)
            msg += f"\n    최대 지연이 duration의 {share * 100:.0f}%"
            msg += (
                " → 처리량은 median TPOT로 교차 검증하세요"
                if share < 0.25
                else " → 처리량과 mean/p95 TTFT를 신뢰할 수 없습니다"
            )
        elif not r.ttfts_ms:
            msg += (
                "\n    개별 TTFT가 없어 원인을 특정할 수 없습니다 (--save-detailed 이전 측정)"
                "\n    → 처리량과 mean/p95 TTFT를 신뢰할 수 없습니다"
            )
        out.append(msg)
    return out


def summary(rows: list[Result], label: str | None = None) -> str:
    if not rows:
        return "결과가 없습니다."

    suffix = f" — {label}" if label else ""
    out: list[str] = []
    meta = rows[0].meta
    if meta:
        kv = meta.get("kv_cache_size")
        kv_text = f"{kv:,}" if kv is not None else "?"
        method = decoding_method(meta)
        spec = f"{method} / " if method else ""
        out.append(
            f"측정 조건: vLLM {meta.get('vllm_version', '?')} / {meta.get('mode', '?')} / "
            f"KV {kv_text} / {spec}env {meta.get('serve_env') or '-'} / "
            f"warmup={meta.get('warmup')}\n"
        )

    out.append(f"### 처리량{suffix}\n")
    out.append("| 시나리오 | 완료 요청 | 요청/s | 출력 tok/s | 총 tok/s |")
    out.append("|---|---|---|---|---|")
    for r in rows:
        out.append(
            f"| {r.label} | {r.data.get('completed')} | {_fmt(r.get('request_throughput'))} "
            f"| {_fmt(r.get('output_throughput'))} | {_fmt(r.get('total_token_throughput'))} |"
        )

    for title, key in (
        ("TTFT — 첫 토큰까지 걸리는 시간 (ms)", "ttft"),
        ("TPOT — 토큰 하나 만드는 평균 시간 (ms)", "tpot"),
        ("ITL — 토큰 사이 간격 (ms)", "itl"),
        ("E2EL — 전체 응답 시간 (ms)", "e2el"),
    ):
        out.append(f"\n### {title}\n")
        out.append("| 시나리오 | p50 | p95 | p99 |")
        out.append("|---|---|---|---|")
        for r in rows:
            out.append(
                f"| {r.label} | {_fmt(r.get(f'p50_{key}_ms'))} "
                f"| {_fmt(r.get(f'p95_{key}_ms'))} | {_fmt(r.get(f'p99_{key}_ms'))} |"
            )

    out.append("\n### 추측 디코딩 작동 여부\n")
    out.append("| 시나리오 | ITL/TPOT | 해석 |")
    out.append("|---|---|---|")
    for r in rows:
        ratio = r.itl_tpot
        verdict = "-" if ratio is None else ("미작동 (스텝당 1토큰)" if ratio < 1.1 else f"작동 (스텝당 {ratio:.2f}토큰)")
        out.append(f"| {r.label} | {_fmt(ratio)} | {verdict} |")

    warn = suspects(rows)
    if warn:
        out.append("\n### 경고\n")
        out.extend(f"- {w}" for w in warn)

    return "\n".join(out)


def compare(a_dir: Path, b_dir: Path, a_label: str = "A", b_label: str = "B") -> str:
    """Compare two runs scenario by scenario."""
    a = {r.scenario: r for r in load(a_dir)}
    b = {r.scenario: r for r in load(b_dir)}
    shared = [s.key for s in SCENARIOS if s.key in a and s.key in b]
    if not shared:
        return f"공통 시나리오가 없습니다: {a_dir} vs {b_dir}"

    out = [f"### {a_label} vs {b_label}\n"]
    for meta_dir, meta_label in ((a, a_label), (b, b_label)):
        first = next(iter(meta_dir.values())).meta
        if first:
            method = decoding_method(first)
            spec = f"{method} " if method else ""
            out.append(
                f"- {meta_label}: vLLM {first.get('vllm_version', '?')} "
                f"{spec}env={first.get('serve_env') or '-'} warmup={first.get('warmup')} "
                f"측정 {first.get('measured_at', '?')}"
            )
    out.append("")
    # median TPOT is listed next to throughput because it is immune to the TTFT
    # tail, so it independently confirms or contradicts the throughput delta.
    out.append(
        f"| 시나리오 | {a_label} tok/s | {b_label} tok/s | 변화 "
        f"| {a_label} TPOT | {b_label} TPOT | TPOT 변화 | ITL/TPOT ({b_label}) |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for key in shared:
        ra, rb = a[key], b[key]
        ta, tb = ra.get("output_throughput"), rb.get("output_throughput")
        pa, pb = ra.get("median_tpot_ms"), rb.get("median_tpot_ms")
        delta = f"{(tb - ta) / ta * 100:+.1f}%" if ta and tb else "-"
        # Lower TPOT is better, so invert the sign to keep "+" meaning faster.
        pdelta = f"{(pa - pb) / pa * 100:+.1f}%" if pa and pb else "-"
        out.append(
            f"| {SCENARIO_BY_KEY[key].label} | {_fmt(ta)} | {_fmt(tb)} | {delta} "
            f"| {_fmt(pa)} | {_fmt(pb)} | {pdelta} | {_fmt(rb.itl_tpot)} |"
        )

    warn = [f"{a_label} {w}" for w in suspects(list(a.values()))]
    warn += [f"{b_label} {w}" for w in suspects(list(b.values()))]
    if warn:
        out.append("\n**TTFT 분산이 큰 시나리오:**\n")
        out.extend(f"- {w}" for w in warn)

    return "\n".join(out)
