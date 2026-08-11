#!/usr/bin/env bash
# vLLM nightly 기반 uv 환경 구성. K-EXAONE 2.0 전용.
#
# 사용법: bash scripts/setup-uv-env-nightly.sh <uv-프로젝트-디렉터리>
#
# setup-uv-env.sh(stable용)와 갈라놓은 이유
#   1) flashinfer-jit-cache 버전을 고정할 수 없습니다. nightly가 pin하는
#      flashinfer-python 버전이 계속 바뀌므로, 설치된 버전을 읽어 맞는
#      jit-cache를 나중에 넣습니다(stable용은 pyproject에 0.6.14로 박아둡니다).
#   2) nightly는 torch 2.13을 씁니다. stable 경로의 CUDA 우회가 그대로
#      필요한지 여기서 다시 검증합니다(버전이 다르면 상황도 달라집니다).
#
# USE_FORK=1로 실행하면 모델 README가 안내하는 포크를 대신 설치합니다.
# nightly가 회귀했을 때의 탈출구입니다. 다만 소스 빌드라 30~60분 걸립니다.

set -euo pipefail

PROJECT_DIR="${1:?사용법: bash scripts/setup-uv-env-nightly.sh <uv-프로젝트-디렉터리>}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
cd "$PROJECT_DIR"

if [ ! -f pyproject.toml ]; then
  echo "ERROR: $PROJECT_DIR 에 pyproject.toml이 없습니다." >&2
  exit 1
fi

VENV="$PROJECT_DIR/.venv"
CU13="$VENV/lib/python3.12/site-packages/nvidia/cu13"
USE_FORK="${USE_FORK:-0}"

echo "project : $PROJECT_DIR"
echo "mode    : $([ "$USE_FORK" = "1" ] && echo 'README 포크 (소스 빌드)' || echo 'nightly wheel')"

echo "[1/6] python3.12-dev 설치 확인 (DeepGEMM C++ 확장 / Triton JIT 컴파일에 필요)"
if [ ! -f /usr/include/python3.12/Python.h ]; then
  sudo apt-get update -qq && sudo apt-get install -y python3.12-dev
fi

if [ "$USE_FORK" = "1" ]; then
  echo "[2/6] 모델 README의 포크 설치 (소스 빌드, 오래 걸립니다)"
  uv venv --python 3.12
  # shellcheck source=/dev/null
  source "$VENV/bin/activate"
  uv pip install "git+https://github.com/lkm2835/vllm@add-k-exaone2" --torch-backend auto
  uv pip install "git+https://github.com/nuxlear/transformers@add-k-exaone2"
  uv pip install setuptools wheel
else
  echo "[2/6] uv sync (vllm nightly + 빌드 도구)"
  uv sync --group build --python 3.12
fi

echo "[3/6] 설치된 버전 확인"
"$VENV/bin/python" - <<'PY'
import importlib.metadata as m
for p in ("vllm", "torch", "transformers", "flashinfer-python"):
    try:
        print(f"      {p:20} {m.version(p)}")
    except Exception:
        print(f"      {p:20} (없음)")
PY

echo "[4/6] K-EXAONE 아키텍처 등록 확인"
# 이것이 이 환경의 존재 이유입니다. config는 ExaoneMoeForCausalLM(소문자 e)이고
# vLLM 0.26.0 stable은 대문자 E로 등록해서 해석에 실패합니다.
"$VENV/bin/python" - <<'PY'
import sys
from vllm.model_executor.models import registry as R
models = R._VLLM_MODELS
need = ["ExaoneMoeForCausalLM", "ExaoneMoeMTP"]
missing = [n for n in need if n not in models]
for n in need:
    print(f"      {n:26} {'OK' if n in models else '없음'}")
if missing:
    print(f"ERROR: {missing} 가 등록되지 않았습니다.", file=sys.stderr)
    print("       nightly가 회귀했을 수 있습니다. USE_FORK=1로 다시 실행하세요.", file=sys.stderr)
    sys.exit(1)
PY

echo "[5/6] FlashInfer 사전 컴파일 커널 설치 (기동 중 JIT 컴파일 제거)"
# 버전을 고정하지 않고 설치된 flashinfer-python에 맞춥니다. 어긋나면 커널을
# 못 찾아 조용히 JIT 경로로 돌아가 기동에 수십 분이 추가됩니다.
FI_VER="$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null || echo "")"
if [ -z "$FI_VER" ]; then
  echo "      flashinfer-python이 없습니다. 건너뜁니다."
else
  echo "      flashinfer-python $FI_VER 에 맞는 jit-cache 설치 시도"
  if ! uv pip install --no-deps "flashinfer-jit-cache==${FI_VER}" \
       --index-url https://flashinfer.ai/whl/cu130 2>/dev/null; then
    echo "      경고: flashinfer-jit-cache==${FI_VER} 를 찾지 못했습니다." >&2
    echo "            기동 중 JIT 컴파일로 시간이 더 걸립니다(동작은 합니다)." >&2
  fi
fi

echo "[6/6] CUDA 툴체인 확인 + DeepGEMM 빌드"
# stable 경로에서 필요했던 우회가 nightly(torch 2.13)에서도 필요한지 확인합니다.
if [ -d "$CU13" ]; then
  ln -sfn lib "$CU13/lib64" 2>/dev/null || true
  [ -e "$CU13/lib/libcudart.so.13" ] && ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
  [ -e "$CU13/lib/libnvrtc.so.13" ] && ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"

  export CUDA_HOME="$CU13"
  export PATH="$CU13/bin:$PATH"

  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tmpdir"' EXIT
  cat > "$tmpdir/probe.cu" <<'CU'
#include <cuda_runtime.h>
#include <cuda/std/type_traits>   // cccl — 버전 불일치가 여기서만 드러납니다
#include <cstdio>
int main() { int n = 0; cudaGetDeviceCount(&n); printf("%d\n", n); return 0; }
CU
  if "$CU13/bin/nvcc" -I"$CU13/include" -I"$CU13/include/cccl" -L"$CU13/lib" \
       -lcudart -arch=sm_100 "$tmpdir/probe.cu" -o "$tmpdir/probe" 2>"$tmpdir/err"; then
    gpus="$(LD_LIBRARY_PATH="$CU13/lib" "$tmpdir/probe")"
    echo "      OK: nvcc 컴파일/링크 성공, GPU $gpus 장 인식"

    curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/main/tools/install_deepgemm.sh" \
      -o "$tmpdir/install_deepgemm.sh"
    # shellcheck source=/dev/null
    source "$VENV/bin/activate"
    if bash "$tmpdir/install_deepgemm.sh"; then
      "$VENV/bin/python" -c "import deep_gemm" 2>/dev/null \
        && echo "      deep_gemm import OK" \
        || echo "      경고: deep_gemm import 실패 (CUDA_HOME은 serve.sh가 설정합니다)"
    else
      echo "      경고: DeepGEMM 빌드 실패. FP8 성능이 떨어질 수 있습니다." >&2
    fi
  else
    echo "      경고: nvcc 검증 실패 — DeepGEMM 빌드를 건너뜁니다." >&2
    head -3 "$tmpdir/err" >&2
  fi
else
  echo "      nvidia/cu13 디렉터리가 없습니다. DeepGEMM 빌드를 건너뜁니다."
fi

echo
echo "완료. serve.sh로 서버를 실행하세요."
