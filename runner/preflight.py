"""Pre-start environment checks, to avoid measuring a silently degraded setup."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import log
from .models import Model

_log = log.get("preflight")


def _run(python: Path, code: str, env: dict[str, str] | None = None) -> str | None:
    out = subprocess.run(
        [str(python), "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
    )
    return out.stdout.strip() if out.returncode == 0 else None


def check(model: Model, needs_deepgemm: bool = True) -> list[str]:
    """Return a list of problems; empty means the environment is usable."""
    problems: list[str] = []
    python = model.venv_python
    if not python.is_file():
        return [f"venv가 없습니다: {python}"]

    problems += _check_exaone_lm_head_patch(model, python)

    # A venv hardcodes its absolute path into activate and every console script
    # shebang, so renaming the model folder silently breaks `vllm` lookup while
    # a direct python invocation still works.
    activate = python.parent / "activate"
    expected = str(python.parent.parent)
    if activate.is_file() and expected not in activate.read_text():
        problems.append(
            f"venv 내부 경로가 현재 위치와 다릅니다 ({expected}). "
            "폴더를 옮겼거나 이름을 바꾼 경우입니다. serve.sh의 activate가 듣지 않아 "
            "'vllm: not found'로 기동에 실패합니다"
        )

    if needs_deepgemm:
        # deep_gemm looks for nvcc at import time, so CUDA_HOME must be set or
        # even a healthy install fails the probe.
        cuda_home = python.parent.parent / "lib/python3.12/site-packages/nvidia/cu13"
        if _run(python, "import deep_gemm", {"CUDA_HOME": str(cuda_home)}) is None:
            problems.append(
                "deep_gemm을 import할 수 없습니다. FP8 경로가 느린 커널로 폴백합니다. "
                "uv/setup.sh를 다시 실행하세요"
            )

    ver = "import importlib.metadata as m; print(m.version({!r}).split('+')[0])"
    fi_py = _run(python, ver.format("flashinfer-python"))
    fi_jit = _run(python, ver.format("flashinfer-jit-cache"))
    if fi_py and fi_jit and fi_py != fi_jit:
        problems.append(
            f"flashinfer-python({fi_py}) != flashinfer-jit-cache({fi_jit}). "
            "사전 컴파일 커널을 못 찾아 기동에 수십 분이 걸립니다"
        )

    for p in problems:
        _log.error("%s", p)
    return problems


def _check_exaone_lm_head_patch(model: Model, python: Path) -> list[str]:
    """NVFP4 K-EXAONE needs a vLLM patch that passes prefix to ParallelLMHead.

    Without it lm_head gets quantized despite being in exclude_modules, and the
    parameter is built at half width (3072 vs 6144), failing at load time.
    """
    if "nvfp4" not in model.key or "exaone" not in model.key:
        return []
    src = (
        python.parent.parent
        / "lib/python3.12/site-packages/vllm/model_executor/models/exaone_moe.py"
    )
    if not src.is_file():
        return []
    if 'prefix=maybe_prefix(prefix, "lm_head")' in src.read_text():
        return []
    return [
        "exaone_moe.py에 lm_head prefix 패치가 없습니다. NVFP4 로딩이 shape 불일치로 "
        "실패합니다(3072 vs 6144). "
        f"bash scripts/patch-exaone-lm-head.sh {model.root / 'uv'} 를 실행하세요"
    ]
