#!/usr/bin/env bash
# Build a shared vLLM serving environment with uv only. Validated on 8xB200.
#
# Usage: each model's uv/setup.sh calls this script.
#   bash scripts/setup-uv-env.sh <uv-project-directory>
#
# Only pyproject.toml version pins differ by model. The five workarounds below
# are shared and therefore live in one place.
#
# Five issues handled here (details: troubleshooting/uv-native-setup-b200.md):
#
# 1) libcudart.so / libnvrtc.so link failures. pip CUDA packages under
#    nvidia/cu13 use lib instead of lib64 and provide only versioned names such
#    as libcudart.so.13. The linker expects unversioned names, so create lib64
#    -> lib plus libcudart.so and libnvrtc.so symlinks. DeepSeek-V4-Flash only
#    exposed -lcudart; building DeepGEMM from source also links nvrtc.
#
# 2) Missing Python.h. The DeepGEMM C++ extension (deep_gemm._C) and Triton JIT
#    perform host compilation and require python3.12-dev.
#
# 3) nvcc 13.3.73 and CUDA runtime header 13.0.96 mismatch. cccl's
#    cuda_toolkit.h requires CUDART_VERSION to match nvcc exactly and otherwise
#    fails with "CUDA compiler and CUDA toolkit headers are incompatible."
#    PyTorch requires 13.0.96, so pyproject.toml cannot simply change it; the
#    runtime is raised to 13.3.29 with --no-deps to match nvcc.
#    This error appears only when cccl is included. A cuda_runtime.h-only probe
#    passes, so validation must compile cccl as well to catch the real failure.
#
# 4) DeepGEMM is absent from the vLLM 0.26.0 wheel. Both models use block-scaled
#    FP8 with weight_block_size [128,128]. The GLM-5.2 recipe calls it "required
#    for FP8 performance"; V4-Pro lists it as a dependency and uses
#    --moe-backend deep_gemm_mega_moe on Blackwell. Build it from source with
#    vLLM's tools/install_deepgemm.sh, which takes about two minutes.
#
# 5) FlashInfer kernel JIT can take tens of minutes. With only
#    flashinfer-python, ptxas compiles kernels individually during startup,
#    taking up to five minutes each while GPU utilization remains at zero.
#    flashinfer-jit-cache supplies 956 precompiled kernels (2.0 GB) and removes
#    that delay. It is available only from the flashinfer.ai index, not PyPI.
#
# The FlashInfer upgrade from the DeepSeek-V4-Flash guide is unnecessary here:
# vLLM 0.26.0 already pins flashinfer-python 0.6.14.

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
# Version pins, the nvidia-cuda-runtime override, and the flashinfer.ai index
# are declared in pyproject.toml. --group build adds only setuptools and wheel
# for the DeepGEMM build. `uv sync` creates or reuses .venv automatically; a
# separate `uv venv` would fail on the second run with "already exists."
uv sync --group build --python 3.12

echo "[3/5] 링커용 심볼릭 링크 생성 (lib64, libcudart.so, libnvrtc.so)"
# Create links only after uv sync has created lib/.
ln -sfn lib "$CU13/lib64"
ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"

export CUDA_HOME="$CU13"
export PATH="$CU13/bin:$PATH"

# A version mismatch hides the precompiled kernels and silently falls back to
# JIT, adding tens of minutes. Fail early here.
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
#include <cuda/std/type_traits>   // cccl exposes the version mismatch here
#include <cstdio>
int main() { int n = 0; cudaGetDeviceCount(&n); printf("%d\n", n); return 0; }
CU
"$CU13/bin/nvcc" -I"$CU13/include" -I"$CU13/include/cccl" -L"$CU13/lib" -lcudart \
  -arch=sm_100 "$tmpdir/probe.cu" -o "$tmpdir/probe"
gpus="$(LD_LIBRARY_PATH="$CU13/lib" "$tmpdir/probe")"
echo "      OK: nvcc 컴파일/링크/실행 성공, GPU $gpus 장 인식"

echo "[5/5] DeepGEMM 소스 빌드 (vLLM 공식 스크립트, FP8 성능에 필요)"
#
# Ordering matters: this step must follow uv sync. deep_gemm is installed from
# source and is not declared in pyproject.toml, so a later `uv sync` removes it
# as an undeclared package. Rerun this script after editing pyproject.toml to
# restore DeepGEMM; the validation below detects its absence. It cannot be
# declared normally because PyPI has no wheel and it must be compiled for the
# local CUDA architecture.
curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/${VLLM_REF}/tools/install_deepgemm.sh" \
  -o "$tmpdir/install_deepgemm.sh"
# The installer calls `python3 setup.py bdist_wheel`. Without activating the
# venv, it selects system Python and fails with "ModuleNotFoundError: No module
# named 'torch'" because DeepGEMM's setup.py imports torch.
# shellcheck source=/dev/null
source "$VENV/bin/activate"
bash "$tmpdir/install_deepgemm.sh"

# CUDA_HOME is also required at runtime because deep_gemm finds nvcc on import.
# serve.sh exports it; this script only validates the installation.
"$VENV/bin/python" -c "import deep_gemm; print('      deep_gemm import OK')"

echo
echo "완료. serve.sh로 서버를 실행하세요."
