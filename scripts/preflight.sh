#!/usr/bin/env bash
# Preflight checks sourced by serve.sh immediately before startup. They prevent
# the server from starting with a silently broken environment.
#
# Why this is needed: deep_gemm is built from source and cannot be declared in
# pyproject.toml. A later `uv sync`, for example after adding a dependency,
# removes it as an undeclared package. The FP8 path then silently falls back to
# a slower kernel and contaminates benchmark results.
#
# Usage: `bash "$REPO_ROOT/scripts/preflight.sh"` from serve.sh.
# Required variables: VENV_PY (venv Python path), NEEDS_DEEPGEMM (0 or 1).

set -uo pipefail

: "${VENV_PY:?preflight: VENV_PY를 설정하세요}"
: "${NEEDS_DEEPGEMM:=1}"

preflight_fail=0

if [ "$NEEDS_DEEPGEMM" = "1" ]; then
  # deep_gemm looks for nvcc during import. Without CUDA_HOME, even a valid
  # installation fails with AssertionError. Use the same value exported by
  # serve.sh so this check tests installation status only.
  venv_root="$(dirname "$(dirname "$VENV_PY")")"
  probe_cuda_home="${CUDA_HOME:-$venv_root/lib/python3.12/site-packages/nvidia/cu13}"
  if ! CUDA_HOME="$probe_cuda_home" "$VENV_PY" -c 'import deep_gemm' >/dev/null 2>&1; then
    echo "preflight: deep_gemm을 import할 수 없습니다." >&2
    echo "  FP8 블록 스케일 GEMM 경로가 느린 커널로 폴백하므로 벤치마크가 왜곡됩니다." >&2
    echo "  uv/setup.sh를 다시 실행해서 DeepGEMM을 복구하세요" >&2
    echo "  (uv sync가 선언되지 않은 deep_gemm을 제거했을 수 있습니다)." >&2
    preflight_fail=1
  fi
fi

# A.X K2 uses an axk2 backport that is absent upstream. If `uv sync` reinstalls
# vLLM, the backport disappears and startup fails with "AXK2ForCausalLM is not
# supported." Check it only when NEEDS_AXK2=1.
if [ "${NEEDS_AXK2:-0}" = "1" ]; then
  if ! "$VENV_PY" -c 'from vllm.model_executor.models.registry import ModelRegistry
import sys
sys.exit(0 if "AXK2ForCausalLM" in ModelRegistry.get_supported_archs() else 1)' >/dev/null 2>&1; then
    echo "preflight: vLLM에 AXK2ForCausalLM이 등록되어 있지 않습니다." >&2
    echo "  upstream에는 없는 모델이라 이식이 필요합니다(uv sync가 지웠을 수 있습니다)." >&2
    echo "  bash scripts/patch-axk2-support.sh models/ax-k2-fp8/uv 를 실행하세요." >&2
    preflight_fail=1
  fi
fi

# A flashinfer-python and flashinfer-jit-cache version mismatch hides the
# precompiled kernels and silently falls back to JIT, adding tens of minutes.
fi_py="$("$VENV_PY" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null || echo "")"
fi_jit="$("$VENV_PY" -c 'import importlib.metadata as m; print(m.version("flashinfer-jit-cache").split("+")[0])' 2>/dev/null || echo "")"
if [ -n "$fi_py" ] && [ -n "$fi_jit" ] && [ "$fi_py" != "$fi_jit" ]; then
  echo "preflight: flashinfer-python($fi_py) != flashinfer-jit-cache($fi_jit)." >&2
  echo "  사전 컴파일 커널을 못 찾아 기동 중 JIT 컴파일로 수십 분이 걸립니다." >&2
  preflight_fail=1
fi

if [ "$preflight_fail" = "1" ]; then
  echo "preflight: 실패. 위 항목을 고친 뒤 다시 실행하세요." >&2
  exit 1
fi
