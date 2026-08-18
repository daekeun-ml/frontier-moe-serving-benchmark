#!/usr/bin/env bash
# Serve NVIDIA Nemotron-3-Ultra-550B-A55B BF16 on 8xB200 using AWS DLC.
#
# See ../uv/serve.sh for flag rationale. This file documents container details.
#
# The recipe specifies vllm/vllm-openai:v0.22.0, matching min_vllm_version.
# AWS DLC 0.26.0 matches the uv path for equivalent comparisons and includes
# flashinfer-jit-cache to avoid startup JIT. If 0.26.0 fails, set
# IMAGE=vllm/vllm-openai:v0.22.0.
#
# Do not install DeepGEMM. This BF16 checkpoint does not use the block-scaled
# FP8 GEMM path.
#
# --ipc=host: vLLM workers communicate through shared memory.
# --entrypoint bash: bypass the DLC's sagemaker_entrypoint.sh when running
#   directly on EC2.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16}"
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
TP="${TP:-8}"
GPU_UTIL="${GPU_UTIL:-0.90}"
SPEC_DECODING="${SPEC_DECODING:-1}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"
BENCH_MODE="${BENCH_MODE:-0}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-nemotron}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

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
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 \
  --entrypoint bash \
  "${IMAGE}" \
  -c "
    set -euo pipefail
    exec vllm serve /model \
      --served-model-name nemotron-3-ultra \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --kv-cache-dtype fp8 \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS} \
      --gpu-memory-utilization ${GPU_UTIL} \
      --enable-flashinfer-autotune \
      --async-scheduling \
      --mamba-backend triton \
      --mamba-ssm-cache-dtype float32 \
      --tool-call-parser qwen3_coder \
      --enable-auto-tool-choice \
      --reasoning-parser nemotron_v3 \
      ${extra_args}
  "
