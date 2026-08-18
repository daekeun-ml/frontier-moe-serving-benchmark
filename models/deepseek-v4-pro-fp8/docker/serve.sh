#!/usr/bin/env bash
# Serve DeepSeek-V4-Pro on 8xB200 183 GiB with full-mesh NVLink using AWS DLC.
#
# See ../uv/serve.sh for flag rationale and source YAML sections. This file
# documents only container-specific behavior.
#
# WITH_DEEPGEMM defaults to 1, unlike GLM-5.2. V4-Pro uses
# --moe-backend deep_gemm_mega_moe on Blackwell, which requires DeepGEMM.
# AWS DLC 0.26.0 does not include it, so each container builds it in about two
# minutes. To skip the build at lower performance, set WITH_DEEPGEMM=0 and
# MOE_BACKEND=auto.
#
# Three workarounds required to build DeepGEMM inside the container:
#   1) Forty-eight math-library headers are missing from system CUDA. The image
#      has both system CUDA at /usr/local/cuda and pip CUDA under nvidia/cu13.
#      System include has 87 headers, while 48 more such as cusparse.h,
#      cusolverDn.h, cufft.h, and cupti*.h exist only in pip CUDA. PyTorch's
#      ATen/cuda/CUDAContextLight.h includes them, so symlink only the missing
#      headers into system CUDA. Fixing them one by one causes a long sequence
#      of failures.
#      Using pip CUDA as CUDA_HOME is worse: its nvcc is 13.3 but
#      CUDART_VERSION is 13000, reproducing the cccl mismatch from the uv path.
#      It also lacks lib64 and unversioned link names. System CUDA has matching
#      nvcc 13.0.88 and CUDART 13000 plus cccl, so borrow only the headers.
#   2) libnvrtc.so is absent. Only libnvrtc.so.13 exists, so -lnvrtc fails.
#   3) Set VLLM_DOCKER_BUILD_CONTEXT=1. The installer uses `uv pip install` for
#      the wheel, but the container has no venv and otherwise reports "No
#      virtual environment found." This variable makes it add --system.
#
# AWS DLC uses vLLM 0.26.0, matching the uv path for equivalent comparisons,
# and includes EFA/OFI-NCCL for multi-node use. The image already contains
# flashinfer-jit-cache and flashinfer-cubin, avoiding startup JIT.
#
# --ipc=host: vLLM workers communicate through shared memory. Without it, the
#   default 64 MB limit stalls startup.
# --entrypoint bash: bypass the DLC's sagemaker_entrypoint.sh when running
#   directly on EC2.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/DeepSeek-V4-Pro}"
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
MOE_BACKEND="${MOE_BACKEND:-deep_gemm_mega_moe}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-1}"
SPEC_DECODING="${SPEC_DECODING:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-2}"
VLLM_REF="${VLLM_REF:-v0.26.0}"

# Keep torch.compile and FlashInfer caches on the host for reuse.
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-v4pro}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

deepgemm_setup=''
if [ "$WITH_DEEPGEMM" = "1" ]; then
  # CUDA_HOME is required after the build because deep_gemm finds nvcc on import.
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

spec_args=''
if [ "$SPEC_DECODING" = "1" ]; then
  spec_args="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}'"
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
      --served-model-name deepseek-v4-pro \
      --tensor-parallel-size ${TP} \
      --enable-expert-parallel \
      --trust-remote-code \
      --kv-cache-dtype fp8 \
      --block-size 256 \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --tokenizer-mode deepseek_v4 \
      --tool-call-parser deepseek_v4 \
      --enable-auto-tool-choice \
      --reasoning-parser deepseek_v4 \
      --attention_config.use_fp4_indexer_cache=True \
      --moe-backend ${MOE_BACKEND} \
      ${spec_args} \
      --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"custom_ops\":[\"all\"]}'
  "
