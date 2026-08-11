#!/usr/bin/env bash
# Inkling-NVFP4 서빙 (8×B200). 기본 이미지는 vLLM nightly.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요. 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# 이미지 선택: 레시피에 nightly_required: true가 있지만 min_vllm_version이
# 0.26.0(현재 최신 stable과 동일)이라, nightly가 실제로 필요한지는 확정적이지
# 않습니다. 다른 모델과 같은 조건으로 비교하기 위해 AWS DLC 0.26.0을 기본으로 씁니다.
#
# nightly를 조사한 결과(2026-08-08 시점, vllm 0.26.1rc1.dev511+g700d39b55):
#   - scipy가 없습니다. Inkling의 vision tower가 scipy를 요구하므로(uv 경로에서
#     같은 이유로 실패했습니다) 별도 설치가 필요합니다. DLC에는 scipy 1.18.0이 있습니다.
#   - nvidia-cutlass-dsl 4.6.0으로 vllm#51286(FA4 SM100 split-KV) 버그 버전입니다.
# nightly로 시도하려면 IMAGE=vllm/vllm-openai:nightly로 넘기고, 그 경우
# EXTRA_PIP="scipy"를 함께 지정하세요.
#
# 이미지에 flashinfer-jit-cache가 있으면 기동 중 JIT 컴파일이 없습니다
# (DLC 0.26.0에는 0.6.14가 들어 있습니다). 캐시는 호스트에 마운트해
# 재기동 때 재사용되게 했습니다.
#
# --privileged를 붙이는 이유: Inkling 레시피의 실행 예시가 이 플래그를 포함합니다.
#   FLASH_ATTENTION_CUTE_DSL 경로가 커널 컴파일/프로파일링을 위해 넓은 권한을
#   요구하는 것으로 보입니다. 없이도 뜨면 빼는 편이 안전합니다(PRIVILEGED=0).

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Inkling-NVFP4}"
# 다른 모델과 같은 이미지를 씁니다(비교 조건 통일 + scipy 포함).
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
SPEC_DECODING="${SPEC_DECODING:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"  # vLLM 0.26.0은 Inkling MTP에 1만 허용
BENCH_MODE="${BENCH_MODE:-0}"
PRIVILEGED="${PRIVILEGED:-1}"
# 이미지에 없는 패키지를 기동 전에 넣습니다. nightly 이미지를 쓸 때는
# EXTRA_PIP="scipy"가 필요합니다(nightly에는 scipy가 없어 vision tower가 죽습니다).
EXTRA_PIP="${EXTRA_PIP:-}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-inkling}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

extra_args=''
[ "$BENCH_MODE" = "1" ] && extra_args="$extra_args --no-enable-prefix-caching"
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args="$extra_args --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}'"
fi

docker_args=(--rm --gpus all --ipc=host)
[ "$PRIVILEGED" = "1" ] && docker_args+=(--privileged)

exec docker run "${docker_args[@]}" \
  -p "${PORT}:8000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
  --entrypoint bash \
  "${IMAGE}" \
  -c "
    set -euo pipefail
    ${EXTRA_PIP:+uv pip install --system ${EXTRA_PIP}}
    exec vllm serve /model \
      --served-model-name inkling-nvfp4 \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --tokenizer-mode inkling \
      --kernel-config.enable_flashinfer_autotune=False \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --tool-call-parser inkling \
      --enable-auto-tool-choice \
      --reasoning-parser inkling \
      ${extra_args}
  "
