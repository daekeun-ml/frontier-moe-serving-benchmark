#!/usr/bin/env bash
# Ring-2.6-1T 서빙 (8×B200). AWS Deep Learning Container.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요. 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# 레시피는 CUDA 경로로 도커 대신 pip 설치를 예시로 듭니다(도커 예시는 ROCm 전용:
# vllm/vllm-openai-rocm:v0.20.2). AWS DLC 0.26.0을 쓰는 이유는 uv 경로와 vLLM
# 버전이 같아 비교가 깔끔하고, flashinfer-jit-cache가 들어 있어 기동 중 JIT
# 컴파일이 없기 때문입니다. min_vllm_version 0.20.2 요구는 충족합니다
# (BailingMoeV2.5 MLA RoPE fix vllm#41185가 0.20.1에 들어갔습니다).
#
# 레시피가 features를 비워두었으므로 tool/reasoning 파서를 붙이지 않습니다.
# <think> 태그는 content에 그대로 들어옵니다. 분리하려면 REASONING_PARSER로 지정하세요.
#
# DeepGEMM은 기본 미설치입니다. Ring은 compressed-tensors FP8이고 레시피가 특정
# MoE 백엔드를 강제하지 않습니다. 켜려면 WITH_DEEPGEMM=1.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Ring-2.6-1T}"
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-0}"
BENCH_MODE="${BENCH_MODE:-0}"
REASONING_PARSER="${REASONING_PARSER:-}"
VLLM_REF="${VLLM_REF:-v0.26.0}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-ring}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

deepgemm_setup=''
if [ "$WITH_DEEPGEMM" = "1" ]; then
  deepgemm_setup='
    export CUDA_HOME=/usr/local/cuda
    export VLLM_DOCKER_BUILD_CONTEXT=1
    PIP_CU13=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
    for h in "$PIP_CU13"/include/*.h; do
      b=$(basename "$h")
      [ -e "/usr/local/cuda/include/$b" ] || ln -sfn "$h" "/usr/local/cuda/include/$b"
    done
    ln -sfn libnvrtc.so.13 /usr/local/cuda/lib64/libnvrtc.so
    curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/'"${VLLM_REF}"'/tools/install_deepgemm.sh" -o /tmp/install_deepgemm.sh
    bash /tmp/install_deepgemm.sh
  '
fi

extra_args=''
[ "$BENCH_MODE" = "1" ] && extra_args="$extra_args --no-enable-prefix-caching"
[ -n "$REASONING_PARSER" ] && extra_args="$extra_args --reasoning-parser $REASONING_PARSER"

exec docker run --rm --gpus all \
  --ipc=host \
  -p "${PORT}:8000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
  -e VLLM_DEEP_GEMM_WARMUP=skip \
  --entrypoint bash \
  "${IMAGE}" \
  -c "
    set -euo pipefail
    ${deepgemm_setup}
    exec vllm serve /model \
      --served-model-name ring-2.6-1t \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      ${extra_args}
  "
