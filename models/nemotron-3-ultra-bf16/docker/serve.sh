#!/usr/bin/env bash
# NVIDIA Nemotron-3-Ultra-550B-A55B (BF16) 서빙 (8×B200). AWS Deep Learning Container.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요. 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# 레시피는 docker_image로 vllm/vllm-openai:v0.22.0을 지정합니다(min_vllm_version과 동일).
# AWS DLC 0.26.0을 쓰는 이유는 uv 경로와 vLLM 버전이 같아 비교가 깔끔하고,
# flashinfer-jit-cache가 들어 있어 기동 중 JIT 컴파일이 없기 때문입니다.
# 0.26.0에서 문제가 생기면 IMAGE=vllm/vllm-openai:v0.22.0으로 넘기세요.
#
# DeepGEMM은 설치하지 않습니다. BF16 체크포인트라 FP8 블록 스케일 GEMM 경로를
# 쓰지 않습니다.
#
# --ipc=host: vLLM 워커가 공유 메모리로 통신합니다.
# --entrypoint bash: DLC 기본 entrypoint는 sagemaker_entrypoint.sh라 EC2에서
#   직접 띄울 때는 우회합니다.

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
