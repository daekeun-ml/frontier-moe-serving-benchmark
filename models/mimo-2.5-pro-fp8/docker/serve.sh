#!/usr/bin/env bash
# MiMo-V2.5-Pro 서빙 (8×B200). AWS Deep Learning Container.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요(레시피 YAML의 어느 항목에서 왔는지
# 표시해 두었습니다). 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# 이미지 선택: 레시피는 vllm/vllm-openai:mimov25-cu129를 권하지만, 그 문구는
# min_vllm_version 0.21.0 시점 기준입니다. AWS DLC 0.26.0을 쓰는 이유는
# uv 경로와 vLLM 버전이 같아 두 경로를 같은 조건으로 비교할 수 있고,
# flashinfer-jit-cache가 들어 있어 기동 중 JIT 컴파일이 없기 때문입니다.
# 0.26.0에서 MiMoV2ForCausalLM이 동작하지 않으면 IMAGE=vllm/vllm-openai:mimov25-cu129로
# 넘겨서 레시피 이미지를 쓰세요.
#
# DeepGEMM: MiMo는 블록 스케일 FP8이라 FP8 성능에 DeepGEMM이 쓰이지만,
# V4-Pro처럼 특정 MoE 백엔드를 강제하지 않으므로 기본은 미설치로 둡니다
# (컨테이너 안 빌드는 매번 약 2분이 들고 컨테이너를 지우면 사라집니다).
# 켜려면 WITH_DEEPGEMM=1. 그 경우 필요한 우회 3가지는 V4-Pro와 동일합니다
# (헤더 48개 보충, libnvrtc.so, VLLM_DOCKER_BUILD_CONTEXT=1).
#
# --ipc=host: vLLM 워커가 공유 메모리로 통신합니다. 없으면 기본 64 MB 제한에
#   걸려 기동 중 멈춥니다.
# --entrypoint bash: DLC 기본 entrypoint는 sagemaker_entrypoint.sh라 EC2에서
#   직접 띄울 때는 우회합니다.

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
