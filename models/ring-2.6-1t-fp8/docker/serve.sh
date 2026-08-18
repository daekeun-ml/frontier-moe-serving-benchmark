#!/usr/bin/env bash
# Serve Ring-2.6-1T on 8xB200 using AWS Deep Learning Container.
#
# See ../uv/serve.sh for flag rationale. This file documents container details.
#
# The CUDA recipe demonstrates pip installation rather than Docker; its Docker
# example is ROCm-only at vllm/vllm-openai-rocm:v0.20.2. AWS DLC 0.26.0 matches
# the uv path for equivalent comparisons and includes flashinfer-jit-cache to
# avoid startup JIT. It satisfies min_vllm_version 0.20.2, after the
# BailingMoeV2.5 MLA RoPE fix in vllm#41185 landed in 0.20.1.
#
# The recipe leaves features empty, so no tool or reasoning parser is enabled.
# <think> tags remain in content. Set REASONING_PARSER to split them.
#
# DeepGEMM is disabled by default. Ring uses compressed-tensors FP8, and the
# recipe does not force a specific MoE backend. Set WITH_DEEPGEMM=1 to enable it.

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
