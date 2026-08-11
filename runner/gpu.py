"""GPU occupancy checks and server teardown."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time

from . import log

_log = log.get("gpu")


def memory_used_mib() -> int:
    if not shutil.which("nvidia-smi"):
        return 0
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    return sum(int(x) for x in out.stdout.split() if x.isdigit())


def server_count() -> int:
    """Count vLLM workers by comm, which excludes the probing process itself."""
    out = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True)
    return sum(1 for line in out.stdout.splitlines() if line.startswith("VLLM"))


def _server_pids() -> list[int]:
    out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True)
    pids = []
    for line in out.stdout.splitlines():
        if "grep" in line:
            continue
        if "VLLM::" in line or "vllm serve" in line:
            head = line.split(maxsplit=1)[0]
            if head.isdigit() and int(head) != os.getpid():
                pids.append(int(head))
    return pids


def stop_all(timeout: int = 120) -> bool:
    """Kill servers and wait until GPU memory is actually released.

    A 1 TiB model keeps its memory for a while after the process dies; starting
    a new server in that window makes EngineCore fail its startup handshake.
    """
    for pid in _server_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    if shutil.which("docker"):
        ids = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "stop", "-t", "20", *ids], capture_output=True)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server_count() == 0 and memory_used_mib() < 2000:
            return True
        time.sleep(5)

    _log.warning("%d초 뒤에도 GPU가 완전히 비지 않았습니다 (계속 진행)", timeout)
    return False
