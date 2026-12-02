"""Benchmark runner: warmup, drain between scenarios, and run metadata.

Each scenario runs twice: a discarded warmup pass, then the measured pass. The
server queue is drained before every pass so one scenario cannot inflate the
next one's TTFT.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import log, server
from .models import Model

_log = log.get("bench")


@dataclass(frozen=True)
class Scenario:
    key: str
    input_len: int
    output_len: int
    concurrency: int
    num_prompts: int
    label: str
    # Prompt count for the discarded warmup pass.
    warmup_prompts: int


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("s1-single", 200, 200, 1, 30, "S1. 단일 사용자", 2),
    Scenario("s2-chat", 200, 200, 8, 80, "S2. 일반 대화 (c=8)", 8),
    Scenario("s3-highload", 200, 200, 32, 160, "S3. 높은 부하 (c=32)", 32),
    Scenario("s4-summarize", 4000, 150, 8, 40, "S4. 문서 요약 (c=8)", 8),
    Scenario("s5-codegen", 300, 1000, 8, 40, "S5. 코드 생성 (c=8)", 8),
)

BY_KEY = {s.key: s for s in SCENARIOS}


class BenchError(RuntimeError):
    pass


def _bench_cmd(
    model: Model,
    scenario: Scenario,
    base_url: str,
    served_name: str,
    num_prompts: int,
    out_dir: Path | None,
    filename: str | None,
    bench_command: tuple[str, ...] = (),
) -> list[str]:
    # --ignore-eos fixes the output length so scenarios stay comparable.
    # The tokenizer must be the local path: served-model-name does not exist on
    # the Hub, so bench would fail trying to download it.
    cmd = [
        *(bench_command or (str(model.venv_bin / "vllm"),)),
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        base_url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        served_name,
        "--tokenizer",
        str(model.weights),
        "--dataset-name",
        "random",
        "--random-input-len",
        str(scenario.input_len),
        "--random-output-len",
        str(scenario.output_len),
        "--max-concurrency",
        str(scenario.concurrency),
        "--num-prompts",
        str(num_prompts),
        "--ignore-eos",
        "--seed",
        "42",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,95,99",
    ]
    if out_dir and filename:
        # --save-detailed keeps per-request ttfts/itls. Without it only
        # aggregates survive, and an outlier cannot be diagnosed after the fact.
        cmd += [
            "--save-result",
            "--save-detailed",
            "--result-dir",
            str(out_dir),
            "--result-filename",
            filename,
        ]
    return cmd


def _run_pass(cmd: list[str], log_path: Path | None) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    if log_path:
        log_path.write_text(output, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(output.splitlines()[-15:])
        raise BenchError(f"vllm bench serve 실패 (exit {proc.returncode})\n{tail}")
    return output


def run(
    handle: server.ServerHandle,
    out_dir: Path,
    scenarios: tuple[Scenario, ...] = SCENARIOS,
    warmup: bool = True,
) -> list[Path]:
    """Run scenarios against a live server and write result JSON files."""
    model = handle.model

    if handle.served_name != model.served_name:
        raise BenchError(
            f"서버가 다른 모델을 서빙 중입니다: {handle.served_name} (기대: {model.served_name})"
        )

    # Always start from an empty directory; leftovers from a previous run would
    # mix configurations in one summary table.
    if out_dir.exists():
        stale = [p for sc in SCENARIOS for suffix in (".json", ".log", ".warmup.log")
                 if (p := out_dir / (sc.key + suffix)).exists()]
        if stale:
            _log.info("이전 결과 %d개를 삭제합니다: %s", len(stale), out_dir)
            for f in stale:
                f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    _log.info("서버: %s / 모델: %s / 출력: %s", handle.base_url, handle.served_name, out_dir)
    written: list[Path] = []

    for sc in scenarios:
        _log.info(
            "%s (in=%d out=%d c=%d n=%d)",
            sc.key,
            sc.input_len,
            sc.output_len,
            sc.concurrency,
            sc.num_prompts,
        )

        if warmup:
            server.wait_for_drain(handle.port)
            _log.info("  워밍업 %d요청 (결과 폐기)", sc.warmup_prompts)
            _run_pass(
                _bench_cmd(
                    model, sc, handle.base_url, handle.served_name, sc.warmup_prompts, None, None,
                    handle.bench_command,
                ),
                out_dir / f"{sc.key}.warmup.log",
            )

        # Measure only once the queue is provably empty.
        if not server.wait_for_drain(handle.port):
            _log.warning("  큐가 비지 않은 상태로 측정을 시작합니다")

        _log.info("  측정 %d요청 진행 중", sc.num_prompts)
        output = _run_pass(
            _bench_cmd(
                model, sc, handle.base_url, handle.served_name, sc.num_prompts, out_dir, f"{sc.key}.json",
                handle.bench_command,
            ),
            out_dir / f"{sc.key}.log",
        )

        path = out_dir / f"{sc.key}.json"
        if not path.exists():
            raise BenchError(f"결과 파일이 생성되지 않았습니다: {path}")
        _annotate(path, handle, sc, warmup)
        written.append(path)

        tput = _extract(output, "Output token throughput")
        _log.info("  완료 출력 %s tok/s", tput or "?")

    _log.info("%d/%d 시나리오 완료", len(written), len(scenarios))
    return written


def _annotate(path: Path, handle: server.ServerHandle, sc: Scenario, warmup: bool) -> None:
    """Embed measurement conditions so a result can always be traced back."""
    data = json.loads(path.read_text())
    expected_tokens = sc.num_prompts * sc.output_len
    if (data.get("completed") != sc.num_prompts or data.get("failed", 0)
            or data.get("total_output_tokens") != expected_tokens or not data.get("output_throughput")):
        path.replace(path.with_suffix(".failed.json"))
        raise BenchError(f"{sc.key}: 요청 {data.get('completed')}/{sc.num_prompts}, "
                         f"출력 토큰 {data.get('total_output_tokens')}/{expected_tokens}")
    data["runner_meta"] = {
        **handle.metadata(),
        "scenario": sc.key,
        "warmup": warmup,
        "measured_at": log.utc_stamp(),
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _extract(output: str, prefix: str) -> str | None:
    for line in output.splitlines():
        if line.startswith(prefix):
            return line.rsplit(maxsplit=1)[-1]
    return None


def check_bench_available(model: Model) -> None:
    if not (model.venv_bin / "vllm").is_file():
        raise BenchError(f"vllm 실행 파일이 없습니다: {model.venv_bin / 'vllm'}")
    if not model.weights.is_dir():
        raise BenchError(f"가중치 경로가 없습니다: {model.weights}")
    if not shutil.which("curl"):
        _log.debug("curl 없음 (문제 아님, urllib을 씁니다)")
