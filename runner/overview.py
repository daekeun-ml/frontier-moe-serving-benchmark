"""Compare saved measurements by speculative decoding method."""

from __future__ import annotations

import json
from pathlib import Path

from . import bench, current, models, results

HEADLINE = ("s1-single", "s3-highload", "s5-codegen")
METHODS = ("off", "mtp", "dspark")


def _profiles(model: models.Model, current_only: bool) -> dict[str, Path]:
    if current_only:
        return {method: current.saved_result_dir(model, method) for method in ("off", *model.decoding_methods())}
    dirs = {"off": model.root / "bench-results-spec-off"}
    if model.supports_spec_decoding():
        dirs[model.decoding_method("on")] = model.root / "bench-results-spec-on"
    return dirs


def _load(folder: Path) -> dict[str, results.Result]:
    return {r.scenario: r for r in results.load(folder)}


def table(current_only: bool = False) -> str:
    labels = [s.key.split("-", 1)[0].upper() for s in bench.SCENARIOS]
    rows = ["각 칸은 off / MTP / DSpark 순서입니다. 단위는 출력 tok/s입니다.\n",
            "| 모델 | 정밀도 | vLLM | KV 캐시 (추측 디코딩 off) | " + " | ".join(labels) + " |",
            "|---|---|---|---:|" + "---:|" * len(labels)]
    for m in models.all_models():
        profiles = _profiles(m, current_only)
        runs = {method: _load(folder) for method, folder in profiles.items()}
        if not runs["off"]:
            continue
        missing = {}
        for method, folder in profiles.items():
            smoke = folder / "smoke.json"
            failed = (folder / "failure.json").is_file() or (smoke.is_file() and json.loads(smoke.read_text()).get("passed") is False)
            missing[method] = "실패" if failed else "미측정"
        meta = next(iter(runs["off"].values())).meta
        kv_cache = meta.get("kv_cache_size")
        cells = [m.key, m.precision, meta.get("vllm_version", "-"), f"{kv_cache:,}" if kv_cache else "-"]
        for scenario in bench.SCENARIOS:
            values = []
            for method in METHODS:
                if method not in profiles:
                    values.append("-")
                    continue
                result = runs[method].get(scenario.key)
                value = result.get("output_throughput") if result else None
                values.append(f"{value:,.1f}" if value is not None else missing[method])
            cells.append(" / ".join(values))
        rows.append("| " + " | ".join(cells) + " |")
    rows.append("\n`-`는 해당 환경에서 미지원입니다.")
    return "\n".join(rows)


def spec_deltas(current_only: bool = False) -> str:
    rows = ["| 모델 | 방식 | 초안 토큰 수 | S1 tok/s 변화 | S3 tok/s 변화 | S5 tok/s 변화 | ITL/TPOT | 초안 채택 |",
            "|---|---|---:|---:|---:|---:|---:|---|"]
    for model in models.all_models():
        profiles = _profiles(model, current_only)
        off = _load(profiles["off"])
        if not off:
            continue
        for method in model.decoding_methods():
            if method not in profiles:
                continue
            enabled = _load(profiles[method])
            if not enabled:
                continue
            first = next(iter(enabled.values())).meta
            if first.get("image") != next(iter(off.values())).meta.get("image"):
                continue
            engine_args = first.get("engine_args", [])
            width = model.mtp_tokens if method == "mtp" else model.dspark_tokens
            if "--speculative-config" in engine_args:
                width = json.loads(engine_args[engine_args.index("--speculative-config") + 1])["num_speculative_tokens"]
            cells = [model.key, method, str(width)]
            for scenario in HEADLINE:
                a = off[scenario].get("output_throughput") if scenario in off else None
                b = enabled[scenario].get("output_throughput") if scenario in enabled else None
                cells.append(f"{(b / a - 1) * 100:+.1f}%" if a and b else "미측정")
            peak = max((r.itl_tpot for r in enabled.values() if r.itl_tpot), default=None)
            cells.append(f"{peak:.2f}" if peak else "-")
            accepted = "미확인"
            counter_file = profiles[method] / "spec-counters.json"
            if counter_file.is_file():
                counters = json.loads(counter_file.read_text()).get("counters", {})
                drafted = counters.get("vllm:spec_decode_num_draft_tokens_total")
                count = counters.get("vllm:spec_decode_num_accepted_tokens_total")
                if drafted and count is not None:
                    accepted = f"{count:,} / {drafted:,} ({count / drafted:.3%})"
            cells.append(accepted)
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)
