"""Server startup, readiness wait, and queue observation."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import gpu, log
from .models import Model

_log = log.get("server")

_CONFIG_ERROR = re.compile(
    r"ValidationError|ValueError: |ArgumentError|unrecognized arguments|error: argument"
)
_NET_ERRORS = (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError)


class StartupError(RuntimeError):
    pass


@dataclass
class ServerHandle:
    model: Model
    mode: str
    port: int
    log_path: Path
    served_name: str
    kv_cache_size: int | None
    vllm_version: str | None
    env: dict[str, str] = field(default_factory=dict)
    bench_command: tuple[str, ...] = ()
    runtime_meta: dict = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        return f"http://localhost:{self.port}"

    def metadata(self) -> dict:
        """Measurement conditions to embed alongside benchmark results."""
        return {
            "model_key": self.model.key,
            "mode": self.mode,
            "served_name": self.served_name,
            "kv_cache_size": self.kv_cache_size,
            "vllm_version": self.vllm_version,
            "serve_env": self.env,
            "server_log": self.log_path.name,
            **self.runtime_meta,
        }


def _get_json(url: str, timeout: int = 5) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except _NET_ERRORS:
        return None


def served_model(port: int, timeout: int = 5) -> str | None:
    data = _get_json(f"http://localhost:{port}/v1/models", timeout)
    if not data:
        return None
    try:
        return data["data"][0]["id"]
    except (KeyError, IndexError):
        return None


def queue_depth(port: int) -> tuple[int, int] | None:
    """Return (running, waiting) request counts, or None if /metrics is absent."""
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=5) as resp:
            body = resp.read().decode()
    except _NET_ERRORS:
        return None

    def scrape(metric: str) -> int:
        for line in body.splitlines():
            if line.startswith(f"vllm:{metric}{{"):
                return int(float(line.rsplit(maxsplit=1)[-1]))
        return 0

    return scrape("num_requests_running"), scrape("num_requests_waiting")


def wait_for_drain(port: int, timeout: int = 180) -> bool:
    """Block until the server queue is empty, so scenarios cannot overlap."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        depth = queue_depth(port)
        if depth is None:
            return True
        if depth == (0, 0):
            return True
        time.sleep(2)
    _log.warning("큐가 %d초 안에 비지 않았습니다: %s", timeout, queue_depth(port))
    return False


def start(
    model: Model,
    mode: str = "uv",
    port: int = 8000,
    env: dict[str, str] | None = None,
    log_dir: Path | None = None,
    startup_timeout: int = 2400,
    grace: int = 180,
) -> ServerHandle:
    """Start a server and wait until it serves /v1/models."""
    env = dict(env or {})
    script = model.serve_script(mode)
    if not script.is_file():
        raise StartupError(f"serve 스크립트 없음: {script}")

    log_dir = log_dir or (model.root.parent.parent / ".logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = "-".join(f"{k.lower()}{v}" for k, v in sorted(env.items())) or "default"
    log_path = log_dir / f"{model.key}-{mode}-{tag}-{log.utc_stamp()}.log"

    gpu.stop_all()

    # A leftover server on this port would let verification pass against the
    # wrong process even if our server dies.
    if served_model(port) is not None:
        raise StartupError(f"기동 전에 이미 포트 {port}에 서버가 응답합니다")

    _log.info("기동: %s (%s) env=%s", model.key, mode, env or "-")
    _log.info("서버 로그: %s", log_path)

    with log_path.open("w") as fh:
        proc = subprocess.Popen(
            ["bash", str(script)],
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env={**os.environ, **env},
        )

    started = time.monotonic()
    deadline = started + startup_timeout
    log_size_prev = 0

    while time.monotonic() < deadline:
        served = served_model(port)
        if served is not None:
            text = log_path.read_text(errors="replace")
            kv, ver = _parse_kv_cache(text), _parse_version(text)
            _log.info("READY served=%s kv=%s vllm=%s", served, f"{kv:,}" if kv else "?", ver)
            return ServerHandle(model, mode, port, log_path, served, kv, ver, env)

        text = log_path.read_text(errors="replace") if log_path.exists() else ""

        # Config errors never resolve by waiting, so fail even during grace.
        if _CONFIG_ERROR.search(text):
            proc.kill()
            hint = next((ln.strip()[:300] for ln in text.splitlines() if _CONFIG_ERROR.search(ln)), "")
            raise StartupError(f"설정 오류로 기동 실패: {hint}\n로그: {log_path}")

        if time.monotonic() - started < grace:
            log_size_prev = len(text)
            time.sleep(20)
            continue

        # A growing log means alive. Checking only for processes misjudges the
        # window before workers are forked.
        alive = proc.poll() is None or gpu.server_count() > 0 or len(text) > log_size_prev
        log_size_prev = len(text)
        if not alive:
            time.sleep(15)
            if served_model(port) is not None:
                continue
            errors = [
                ln[:200]
                for ln in text.splitlines()
                if re.search(r"error|Traceback|not supported|No module|assert", ln, re.I)
            ][:10]
            raise StartupError(f"서버가 사라졌습니다\n로그: {log_path}\n" + "\n".join(errors))
        time.sleep(20)

    raise StartupError(f"{startup_timeout}초 안에 기동하지 않았습니다\n로그: {log_path}")


def _parse_kv_cache(text: str) -> int | None:
    matches = re.findall(r"GPU KV cache size: ([\d,]+)", text)
    return int(matches[-1].replace(",", "")) if matches else None


def _parse_version(text: str) -> str | None:
    m = re.search(r"V1 LLM engine \(v([^)]+)\)", text)
    return m.group(1) if m else None
