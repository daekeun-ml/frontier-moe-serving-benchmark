#!/usr/bin/env bash
# Serve MiMo-V2.5-Pro on 8xB200 using AWS Deep Learning Container.
#
# See ../uv/serve.sh for flag rationale and source YAML sections. This file
# documents only container-specific behavior.
#
# Image choice: the recipe recommends vllm/vllm-openai:mimov25-cu129, but that
# statement corresponds to min_vllm_version 0.21.0. AWS DLC 0.26.0 matches the
# uv path for equivalent comparisons and includes flashinfer-jit-cache to avoid
# startup JIT. If MiMoV2ForCausalLM fails on 0.26.0, set
# IMAGE=vllm/vllm-openai:mimov25-cu129 to use the recipe image.
#
# DeepGEMM: MiMo uses block-scaled FP8, so DeepGEMM improves FP8 performance.
# Unlike V4-Pro, it does not force a specific MoE backend, so the build is off
# by default. Building inside the container takes about two minutes and
# disappears with the container. Set WITH_DEEPGEMM=1 to enable it. The required
# workarounds match V4-Pro: add 48 headers, link libnvrtc.so, and set
# VLLM_DOCKER_BUILD_CONTEXT=1.
#
# --ipc=host: vLLM workers communicate through shared memory. Without it, the
#   default 64 MB limit stalls startup.
# --entrypoint bash: bypass the DLC's sagemaker_entrypoint.sh when running
#   directly on EC2.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/MiMo-V2.5-Pro}"
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
GPU_UTIL="${GPU_UTIL:-0.95}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-0}"
SPEC_DECODING="${SPEC_DECODING:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
BENCH_MODE="${BENCH_MODE:-0}"
VLLM_REF="${VLLM_REF:-v0.26.0}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-mimo}"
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
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args="$extra_args --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}'"
fi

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
      --served-model-name mimo-v2.5-pro \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --generation-config vllm \
      --gpu-memory-utilization ${GPU_UTIL} \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --tool-call-parser mimo \
      --enable-auto-tool-choice \
      --reasoning-parser mimo \
      ${extra_args}
  "
