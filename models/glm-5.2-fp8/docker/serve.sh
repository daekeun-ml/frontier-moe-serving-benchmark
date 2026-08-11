#!/usr/bin/env bash
# GLM-5.2-FP8 서빙 (8×B200 183 GiB, NVLink 풀메시). AWS Deep Learning Container.
#
# 이미지를 AWS DLC(public.ecr.aws/deep-learning-containers/vllm)로 고른 이유:
# vLLM 레시피는 vllm/vllm-openai:glm52를 쓰지만, DLC 0.26.0은 uv 경로와 vLLM
# 버전이 같아서 두 경로를 같은 조건으로 비교할 수 있고 EFA/OFI-NCCL이 포함돼
# 멀티노드로 확장할 때 그대로 쓸 수 있습니다.
#
# uv 경로(../uv/setup.sh)의 우회 5가지 중 이미지가 이미 해결해 둔 것:
#   - lib64 / libcudart.so 심볼릭 링크      : 시스템 CUDA가 정상 레이아웃
#   - python3.12-dev (Python.h)            : 포함
#   - nvcc vs CUDA runtime 헤더 버전 불일치 : 둘 다 13.0으로 일관 (nvcc 13.0.88,
#                                             CUDART_VERSION 13000)
#   - FlashInfer JIT 컴파일                 : flashinfer-jit-cache 0.6.14 +
#                                             flashinfer-cubin 0.6.14 사전 설치
#
# 이미지에도 남아서 여기서 처리하는 것:
#   1) deep_gemm 부재 — DLC 0.26.0에는 없습니다. GLM-5.2-FP8은 블록 스케일
#      FP8(weight_block_size [128,128])이고 vLLM 레시피가 DeepGEMM을 "required for
#      FP8 performance"로 명시합니다. 컨테이너 안에서 소스 빌드하면 매번 약 2분이
#      들고 컨테이너를 지우면 사라지므로, 기본값은 DeepGEMM 없이 뜨고
#      WITH_DEEPGEMM=1일 때만 빌드합니다. 성능 비교를 하려면 켜세요.
#   2) CUDA_HOME 미설정 — deep_gemm이 import 시점에 nvcc를 찾습니다.
#      (1)을 켤 때만 의미가 있습니다.
#   3) libnvrtc.so 부재 — DeepGEMM 빌드가 -lnvrtc로 링크합니다. 버전 붙은
#      libnvrtc.so.13은 있으니 링크 이름만 만들어 줍니다.
#
# --ipc=host: vLLM 워커가 공유 메모리로 통신합니다. 없으면 기본 64 MB 제한에
#   걸려 기동 중 멈춥니다.
# --entrypoint bash: DLC 기본 entrypoint는 sagemaker_entrypoint.sh라 EC2에서
#   직접 띄울 때는 우회합니다.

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

# torch.compile / flashinfer 캐시를 호스트에 두어 재기동 때 재사용합니다.
# (없으면 컨테이너를 지울 때마다 torch.compile 약 2분을 다시 씁니다.)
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
