#!/usr/bin/env bash
# serve.sh가 기동 직전에 source하는 사전 점검. 환경이 조용히 깨진 상태로
# 서버를 띄우는 것을 막습니다.
#
# 왜 필요한가: deep_gemm은 소스 빌드라 pyproject.toml에 선언할 수 없고, 그래서
# 나중에 `uv sync`를 다시 돌리면(예: 의존성 하나 추가) "선언되지 않은 패키지"로
# 제거됩니다. 그 상태로 기동하면 FP8 경로가 느린 커널로 조용히 폴백하므로
# 벤치마크 숫자가 오염됩니다. 실제로 겪었습니다.
#
# 사용법: serve.sh 안에서 `bash "$REPO_ROOT/scripts/preflight.sh"`
# 필요한 변수: VENV_PY (venv의 python 경로), NEEDS_DEEPGEMM (0/1)

set -uo pipefail

: "${VENV_PY:?preflight: VENV_PY를 설정하세요}"
: "${NEEDS_DEEPGEMM:=1}"

preflight_fail=0

if [ "$NEEDS_DEEPGEMM" = "1" ]; then
  # deep_gemm은 import 시점에 nvcc를 찾으므로 CUDA_HOME 없이 검사하면
  # 정상 설치된 환경도 AssertionError로 실패합니다. serve.sh가 export하는 것과
  # 같은 값을 여기서도 넣어 "설치 여부"만 판별합니다.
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

# A.X K2는 upstream에 없는 axk2 모델을 이식해서 씁니다. `uv sync`가 vllm을
# 재설치하면 이식분이 사라지고 "AXK2ForCausalLM is not supported"로 기동에
# 실패합니다. NEEDS_AXK2=1일 때만 검사합니다.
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

# flashinfer-python과 flashinfer-jit-cache 버전이 어긋나면 사전 컴파일 커널을
# 찾지 못해 조용히 JIT 경로로 돌아갑니다(기동에 수십 분 추가).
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
