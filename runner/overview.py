"""Cross-model comparison table for the README.

Reads every model's bench-results-spec-{off,on} and prints one markdown table,
skipping models whose results are absent or incomplete.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import current, log, models, results

_log = log.get("overview")

# Scenarios shown in the README summary; the per-model benchmark.md has all five.
HEADLINE = ("s1-single", "s3-highload", "s5-codegen")


def _fmt(v: float | None) -> str:
    return f"{v:.0f}" if isinstance(v, (int, float)) else "-"


def _run(model: models.Model, spec: str, current_only: bool) -> tuple[Path, dict[str, results.Result]]:
    folder = current.result_dir(model, spec) if current_only else model.root / f"bench-results-spec-{spec}"
    return folder, {r.scenario: r for r in results.load(folder)}


def table(current_only: bool = False) -> str:
    rows: list[str] = []
    header = "| 모델 | 정밀도 | vLLM (off) | KV 캐시 |"
    sep = "|---|---|---|---|"
    for sc in HEADLINE:
        label = sc.split("-", 1)[1]
        header += f" {label} off | {label} on |"
        sep += "---|---|"
    rows += [header, sep]

    for m in models.all_models():
        _, off = _run(m, "off", current_only)
        _, on = _run(m, "on", current_only)
        if not off:
            _log.info("%s: spec-off 결과 없음, 건너뜁니다", m.key)
            continue

        meta = next(iter(off.values())).meta
        kv = meta.get("kv_cache_size")
        kv_text = f"{kv:,}" if kv else "-"
        line = f"| {m.key} | {m.precision} | {meta.get('vllm_version') or '-'} | {kv_text} |"
        for sc in HEADLINE:
            a = off.get(sc)
            b = on.get(sc)
            line += f" {_fmt(a.get('output_throughput') if a else None)} |"
            line += f" {_fmt(b.get('output_throughput') if b else None)} |"
        rows.append(line)

    return "\n".join(rows)


def spec_deltas(current_only: bool = False) -> str:
    """Per-model MTP effect: throughput delta and whether MTP actually ran."""
    rows = [
        "| 모델 | draft | S1 tok/s | S3 tok/s | S5 tok/s | ITL/TPOT (on) | 추측 디코딩 작동 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models.all_models():
        _, off = _run(m, "off", current_only)
        on_dir, on = _run(m, "on", current_only)
        if not off or not on:
            continue
        off_image = next(iter(off.values())).meta.get("image")
        on_image = next(iter(on.values())).meta.get("image")
        if off_image and on_image and off_image != on_image:
            continue

        cells = []
        for sc in HEADLINE:
            a, b = off.get(sc), on.get(sc)
            ta = a.get("output_throughput") if a else None
            tb = b.get("output_throughput") if b else None
            cells.append(f"{(tb - ta) / ta * 100:+.1f}%" if ta and tb else "-")

        ratios = [r.itl_tpot for r in on.values() if r.itl_tpot]
        peak = max(ratios) if ratios else None
        works = "O" if peak and peak > 1.1 else "X (스텝당 1토큰)"
        counter_file = on_dir / "spec-counters.json"
        if counter_file.exists():
            counters = json.loads(counter_file.read_text()).get("counters", {})
            if counters.get("vllm:spec_decode_num_draft_tokens_total", 0) > 0:
                accepted = counters.get("vllm:spec_decode_num_accepted_tokens_total", 0)
                works = "O" if accepted > 0 else "X (승인 토큰 0)"
        draft = m.default_draft_tokens() or "-"
        rows.append(
            f"| {m.key} | {draft} | {cells[0]} | {cells[1]} | {cells[2]} "
            f"| {peak:.2f} | {works} |"
            if peak
            else f"| {m.key} | {draft} | {cells[0]} | {cells[1]} | {cells[2]} | - | - |"
        )
    return "\n".join(rows)
