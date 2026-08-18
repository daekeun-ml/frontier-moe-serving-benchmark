#!/usr/bin/env bash
# Serve GLM-5.2-FP8 on 8xB200 183 GiB with full-mesh NVLink using AWS DLC.
#
# Why AWS DLC (public.ecr.aws/deep-learning-containers/vllm): the vLLM recipe
# uses vllm/vllm-openai:glm52, but DLC 0.26.0 matches the uv path's vLLM version
# for equivalent comparisons. It also includes EFA/OFI-NCCL for multi-node use.
#
# Workarounds from ../uv/setup.sh already handled by the image:
#   - lib64 / libcudart.so symlinks        : system CUDA has a normal layout
#   - python3.12-dev (Python.h)            : included
#   - nvcc/runtime-header mismatch         : both consistently use 13.0 (nvcc 13.0.88,
#                                             CUDART_VERSION 13000)
#   - FlashInfer JIT compilation           : flashinfer-jit-cache 0.6.14 and
#                                             flashinfer-cubin 0.6.14 preinstalled
#
# Remaining workarounds handled here:
#   1) deep_gemm is absent from DLC 0.26.0. GLM-5.2-FP8 uses block-scaled FP8
#      with weight_block_size [128,128], and the vLLM recipe calls DeepGEMM
#      "required for FP8 performance." A source build takes about two minutes
#      and disappears with the container, so it is disabled by default and
#      built only with WITH_DEEPGEMM=1. Enable it for performance comparisons.
#   2) CUDA_HOME is unset. deep_gemm finds nvcc during import; this matters only
#      when item 1 is enabled.
#   3) libnvrtc.so is absent. DeepGEMM links -lnvrtc; libnvrtc.so.13 exists, so
#      create only the unversioned link name.
#
# --ipc=host: vLLM workers communicate through shared memory. Without it, the
#   default 64 MB limit stalls startup.
# --entrypoint bash: bypass the DLC's sagemaker_entrypoint.sh when running
#   directly on EC2.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/GLM-5.2-FP8}"
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-0}"
VLLM_REF="${VLLM_REF:-v0.26.0}"

# Keep torch.compile and FlashInfer caches on the host for reuse. Otherwise
# deleting the container adds about two minutes of torch.compile on every run.
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

deepgemm_setup=''
if [ "$WITH_DEEPGEMM" = "1" ]; then
  deepgemm_setup='
    export CUDA_HOME=/usr/local/cuda
    ln -sfn libnvrtc.so.13 /usr/local/cuda/lib64/libnvrtc.so
    curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/'"${VLLM_REF}"'/tools/install_deepgemm.sh" -o /tmp/install_deepgemm.sh
    bash /tmp/install_deepgemm.sh
  '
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
      --served-model-name glm-5.2-fp8 \
      --tensor-parallel-size ${TP} \
      --kv-cache-dtype fp8_e4m3 \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --speculative-config.method mtp \
      --speculative-config.num_speculative_tokens ${NUM_SPEC_TOKENS} \
      --tool-call-parser glm47 \
      --reasoning-parser glm45 \
      --enable-auto-tool-choice
  "
