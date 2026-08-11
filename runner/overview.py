"""Cross-model comparison table for the README.

Reads every model's bench-results-spec-{off,on} and prints one markdown table,
skipping models whose results are absent or incomplete.
"""

from __future__ import annotations

import re

from . import log, models, results

_log = log.get("overview")

# Scenarios shown in the README summary; the per-model benchmark.md has all five.
HEADLINE = ("s1-single", "s3-highload", "s5-codegen")


def _fmt(v: float | None) -> str:
    return f"{v:.0f}" if isinstance(v, (int, float)) else "-"


def table() -> str:
    rows: list[str] = []
    header = "| 모델 | 정밀도 | KV 캐시 |"
    sep = "|---|---|---|"
    for sc in HEADLINE:
        label = sc.split("-", 1)[1]
        header += f" {label} off | {label} on |"
        sep += "---|---|"
    rows += [header, sep]

    for m in models.all_models():
        off = {r.scenario: r for r in results.load(m.root / "bench-results-spec-off")}
        on = {r.scenario: r for r in results.load(m.root / "bench-results-spec-on")}
        if not off:
            _log.info("%s: spec-off 결과 없음, 건너뜁니다", m.key)
            continue

        kv = next(iter(off.values())).meta.get("kv_cache_size")
        line = f"| {m.key} | {m.precision} | {kv:,} |" if kv else f"| {m.key} | {m.precision} | - |"
        for sc in HEADLINE:
            a = off.get(sc)
            b = on.get(sc)
            line += f" {_fmt(a.get('output_throughput') if a else None)} |"
            line += f" {_fmt(b.get('output_throughput') if b else None)} |"
        rows.append(line)

    return "\n".join(rows)


def spec_deltas() -> str:
    """Per-model MTP effect: throughput delta and whether MTP actually ran."""
    rows = [
        "| 모델 | draft | S1 tok/s | S3 tok/s | S5 tok/s | ITL/TPOT (on) | MTP 작동 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models.all_models():
        off = {r.scenario: r for r in results.load(m.root / "bench-results-spec-off")}
        on = {r.scenario: r for r in results.load(m.root / "bench-results-spec-on")}
        if not off or not on:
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
        draft = _draft_tokens(m)
        rows.append(
            f"| {m.key} | {draft} | {cells[0]} | {cells[1]} | {cells[2]} "
            f"| {peak:.2f} | {works} |"
            if peak
            else f"| {m.key} | {draft} | {cells[0]} | {cells[1]} | {cells[2]} | - | - |"
        )
    return "\n".join(rows)


def _draft_tokens(model: models.Model) -> str:
    """Read the default draft count out of serve.sh, ignoring trailing comments."""
    script = model.serve_script("uv")
    if not script.is_file():
        return "-"
    for line in script.read_text().splitlines():
        if line.startswith("NUM_SPEC_TOKENS="):
            m = re.search(r":-(\d+)\}", line)
            if m:
                return m.group(1)
    return "-"
