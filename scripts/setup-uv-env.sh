#!/usr/bin/env bash
# uv만으로 vLLM 서빙 환경 구성 (도커 불필요). 모델 공통. 8×B200 검증.
#
# 사용법: 모델 폴더의 uv/setup.sh가 이 스크립트를 호출합니다.
#   bash scripts/setup-uv-env.sh <uv-프로젝트-디렉터리>
#
# 모델별로 다른 것은 pyproject.toml(버전 pin)뿐이고, 아래 우회 5가지는 동일하므로
# 여기 한 곳에 둡니다.
#
# 이 스크립트가 해결하는 문제 5가지 (상세: troubleshooting/uv-native-setup-b200.md):
#
# 1) libcudart.so / libnvrtc.so 링크 실패 — pip CUDA 패키지(nvidia/cu13)는 lib64가
#    아니라 lib에, 버전 붙은 이름(libcudart.so.13)으로만 둡니다. 링커는 확장자 없는
#    이름을 찾으므로 lib64 -> lib, libcudart.so, libnvrtc.so 심볼릭 링크가 필요합니다.
#    (DeepSeek-V4-Flash 가이드는 -lcudart만 걸렸는데, DeepGEMM을 소스 빌드하면
#     nvrtc까지 링크해서 하나 더 나옵니다.)
#
# 2) Python.h 부재 — DeepGEMM의 C++ 확장(deep_gemm._C)과 Triton JIT이
#    호스트 컴파일을 하므로 python3.12-dev가 필요합니다.
#
# 3) nvcc(13.3.73)와 CUDA runtime 헤더(13.0.96) 불일치 — cccl의
#    cuda_toolkit.h가 CUDART_VERSION과 nvcc 버전이 정확히 같기를 요구해서
#    "CUDA compiler and CUDA toolkit headers are incompatible"로 컴파일이 깨집니다.
#    torch가 13.0.96을 요구하므로 pyproject.toml에는 넣지 못하고, --no-deps로
#    runtime만 13.3.29로 올려 nvcc와 맞춥니다.
#    주의: 이 오류는 cccl을 include할 때만 나타납니다. cuda_runtime.h만 쓰는
#    간단한 probe는 통과하므로, 검증 단계에서 반드시 cccl을 함께 컴파일해야
#    실제 실패를 미리 잡을 수 있습니다([6/7] 단계가 그렇게 되어 있습니다).
#
# 4) DeepGEMM 미포함 — vLLM 0.26.0 wheel에는 deep_gemm이 없습니다. 두 모델 모두
#    블록 스케일 FP8(weight_block_size [128,128])이라 필요합니다. GLM-5.2 레시피는
#    "required for FP8 performance"로, V4-Pro 레시피는 dependencies 항목으로
#    명시합니다(V4-Pro는 Blackwell에서 --moe-backend deep_gemm_mega_moe를 쓰므로
#    선택이 아닙니다). vLLM 공식 tools/install_deepgemm.sh로 소스 빌드합니다(약 2분).
#
# 5) FlashInfer 커널 JIT 컴파일에 수십 분 — flashinfer-python만 있으면 기동 중에
#    ptxas로 커널을 하나씩 컴파일합니다(커널당 최대 5분, GPU 사용률 0%로 멈춘 것처럼
#    보입니다). flashinfer-jit-cache가 사전 컴파일 커널 956개(2.0 GB)를 제공해
#    이 단계를 없앱니다. PyPI에는 없고 flashinfer.ai 인덱스에만 있습니다
#    (AWS DLC 이미지도 같은 방법으로 설치합니다).
#
# 참고: DeepSeek-V4-Flash 가이드의 FlashInfer 업그레이드는 여기서 불필요합니다.
#   vLLM 0.26.0이 이미 flashinfer-python 0.6.14를 pin합니다.

set -euo pipefail

PROJECT_DIR="${1:?사용법: bash scripts/setup-uv-env.sh <uv-프로젝트-디렉터리>}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
cd "$PROJECT_DIR"

if [ ! -f pyproject.toml ]; then
  echo "ERROR: $PROJECT_DIR 에 pyproject.toml이 없습니다." >&2
  exit 1
fi

VENV="$PROJECT_DIR/.venv"
CU13="$VENV/lib/python3.12/site-packages/nvidia/cu13"
VLLM_REF="${VLLM_REF:-v0.26.0}"

echo "project : $PROJECT_DIR"

echo "[1/5] python3.12-dev 설치 확인 (DeepGEMM C++ 확장 / Triton JIT 컴파일에 필요)"
if [ ! -f /usr/include/python3.12/Python.h ]; then
  sudo apt-get update -qq && sudo apt-get install -y python3.12-dev
fi

echo "[2/5] uv sync (vllm + flashinfer-jit-cache + CUDA runtime override + 빌드 도구)"
# 버전 pin, nvidia-cuda-runtime override, flashinfer.ai 인덱스는 모두
# pyproject.toml에 선언되어 있습니다. --group build는 DeepGEMM 빌드용
# setuptools/wheel만 추가로 넣습니다.
# uv sync가 .venv를 알아서 만들고 이미 있으면 재사용하므로, 별도 `uv venv`를
# 호출하지 않습니다(호출하면 두 번째 실행에서 "already exists"로 실패합니다).
uv sync --group build --python 3.12

echo "[3/5] 링커용 심볼릭 링크 생성 (lib64, libcudart.so, libnvrtc.so)"
# uv sync가 lib/를 만든 뒤에 걸어야 합니다.
ln -sfn lib "$CU13/lib64"
ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"

export CUDA_HOME="$CU13"
export PATH="$CU13/bin:$PATH"

# flashinfer-python과 flashinfer-jit-cache 버전이 어긋나면 커널을 못 찾아
# 조용히 JIT 경로로 돌아갑니다(수십 분 지연). 여기서 잡습니다.
fi_py="$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))')"
fi_jit="$("$VENV/bin/python" -c 'import importlib.metadata as m; print(m.version("flashinfer-jit-cache").split("+")[0])')"
if [ "$fi_py" != "$fi_jit" ]; then
  echo "ERROR: flashinfer-python($fi_py) != flashinfer-jit-cache($fi_jit)." >&2
  echo "       pyproject.toml의 flashinfer-jit-cache 버전을 $fi_py로 맞추세요." >&2
  exit 1
fi
echo "      OK: flashinfer-python / jit-cache 버전 일치 ($fi_py)"

echo "[4/5] nvcc 컴파일+링크 검증 (cccl 포함 — 여기서 실패하면 기동 중에 깨짐)"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
cat > "$tmpdir/probe.cu" <<'CU'
#include <cuda_runtime.h>
#include <cuda/std/type_traits>   // cccl — 버전 불일치가 여기서만 드러납니다
#include <cstdio>
int main() { int n = 0; cudaGetDeviceCount(&n); printf("%d\n", n); return 0; }
CU
"$CU13/bin/nvcc" -I"$CU13/include" -I"$CU13/include/cccl" -L"$CU13/lib" -lcudart \
  -arch=sm_100 "$tmpdir/probe.cu" -o "$tmpdir/probe"
gpus="$(LD_LIBRARY_PATH="$CU13/lib" "$tmpdir/probe")"
echo "      OK: nvcc 컴파일/링크/실행 성공, GPU $gpus 장 인식"

echo "[5/5] DeepGEMM 소스 빌드 (vLLM 공식 스크립트, FP8 성능에 필요)"
#
# ⚠️ 순서 주의: 이 단계는 반드시 uv sync 뒤에 와야 합니다. deep_gemm은 소스 빌드로
#    설치되어 pyproject.toml에 선언되지 않으므로, 나중에 `uv sync`를 다시 돌리면
#    "선언되지 않은 패키지"로 간주되어 제거됩니다. pyproject를 수정한 뒤에는
#    이 스크립트를 다시 실행해서 DeepGEMM을 복구하세요(아래 검증이 잡아냅니다).
#    선언적으로 넣지 못하는 이유: PyPI에 wheel이 없고 CUDA 아키텍처에 맞춰
#    소스 빌드해야 합니다.
curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/${VLLM_REF}/tools/install_deepgemm.sh" \
  -o "$tmpdir/install_deepgemm.sh"
# 이 스크립트는 `python3 setup.py bdist_wheel`을 호출합니다. venv를 activate하지 않으면
# 시스템 python3이 잡혀 "ModuleNotFoundError: No module named 'torch'"로 실패합니다
# (DeepGEMM의 setup.py가 torch를 import 합니다).
# shellcheck source=/dev/null
source "$VENV/bin/activate"
bash "$tmpdir/install_deepgemm.sh"

# CUDA_HOME은 런타임에도 필요합니다 (deep_gemm이 import 시점에 nvcc를 찾습니다).
# serve.sh가 export하므로 여기서는 검증만 합니다.
"$VENV/bin/python" -c "import deep_gemm; print('      deep_gemm import OK')"

echo
echo "완료. serve.sh로 서버를 실행하세요."
