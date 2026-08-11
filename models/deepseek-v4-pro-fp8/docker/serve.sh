#!/usr/bin/env bash
# DeepSeek-V4-Pro 서빙 (8×B200 183 GiB, NVLink 풀메시). AWS Deep Learning Container.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요(어느 YAML 항목에서 왔는지 표시해 두었습니다).
# 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# ⚠️ WITH_DEEPGEMM 기본값이 GLM-5.2와 다릅니다(1).
#    V4-Pro는 Blackwell에서 --moe-backend deep_gemm_mega_moe를 쓰는데 이 커널이
#    DeepGEMM을 요구하고, AWS DLC 0.26.0에는 deep_gemm이 없습니다. 따라서 컨테이너
#    안에서 빌드해야 합니다(매번 약 2분). 빌드를 피하려면 WITH_DEEPGEMM=0으로 두고
#    MOE_BACKEND=auto로 실행하세요(성능은 떨어집니다).
#
# 컨테이너 안 DeepGEMM 빌드에 필요한 우회 3가지 (실제로 부딪혀서 알게 된 것):
#   1) 수학 라이브러리 헤더 48개 부재 — 이 이미지는 시스템 CUDA(/usr/local/cuda)와
#      pip CUDA(nvidia/cu13)를 둘 다 갖고 있는데, 시스템 쪽 include에는 87개만 있고
#      cusparse.h / cusolverDn.h / cufft.h / cupti*.h 등 48개가 pip 쪽에만 있습니다.
#      torch 헤더(ATen/cuda/CUDAContextLight.h)가 이들을 include하므로 빌드가 깨집니다.
#      → 시스템에 없는 것만 골라 심볼릭 링크로 보충합니다(하나씩 고치면 cusparse.h
#        다음에 cusolverDn.h가 나오는 식으로 끝이 없습니다).
#      pip CUDA를 CUDA_HOME으로 쓰는 방법은 오히려 나쁩니다: 그쪽 nvcc는 13.3인데
#      CUDART_VERSION은 13000이라 uv 경로에서 겪은 cccl 버전 불일치가 재현되고,
#      lib64와 확장자 없는 링크 이름도 없습니다. 시스템 CUDA는 nvcc 13.0.88 +
#      CUDART 13000으로 일치하고 cccl도 있어서 헤더만 빌려오는 편이 낫습니다.
#   2) libnvrtc.so 부재 — libnvrtc.so.13만 있어 -lnvrtc 링크가 실패합니다.
#   3) VLLM_DOCKER_BUILD_CONTEXT=1 — 설치 스크립트가 `uv pip install`로 wheel을
#      넣는데, 컨테이너에는 venv가 없어 "No virtual environment found"로 실패합니다.
#      이 변수가 설정되면 스크립트가 --system을 붙입니다.
#
# AWS DLC를 고른 이유: vLLM 0.26.0으로 uv 경로와 버전이 같아 비교가 깔끔하고,
# EFA/OFI-NCCL이 포함돼 멀티노드로 확장할 때 그대로 쓸 수 있습니다.
# 이미지에 flashinfer-jit-cache와 flashinfer-cubin이 이미 들어 있어 기동 중
# JIT 컴파일이 없습니다.
#
# --ipc=host: vLLM 워커가 공유 메모리로 통신합니다. 없으면 기본 64 MB 제한에
#   걸려 기동 중 멈춥니다.
# --entrypoint bash: DLC 기본 entrypoint는 sagemaker_entrypoint.sh라 EC2에서
#   직접 띄울 때는 우회합니다.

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

# torch.compile / flashinfer 캐시를 호스트에 두어 재기동 때 재사용합니다.
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-v4pro}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

deepgemm_setup=''
if [ "$WITH_DEEPGEMM" = "1" ]; then
  # CUDA_HOME: deep_gemm이 import 시점에 nvcc를 찾습니다(빌드 후 런타임에도 필요).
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
