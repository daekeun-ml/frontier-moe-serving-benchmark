#!/usr/bin/env bash
# Inkling-NVFP4 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거: vLLM 공식 레시피 원본 YAML
#   https://github.com/vllm-project/recipes/blob/main/models/thinkingmachines/Inkling.yaml
#   https://recipes.vllm.ai/thinkingmachines/Inkling
#
# 모델: 975B total / 41B active (Thinking Machines Lab), 네이티브 멀티모달
#       (text/image/audio in, text out), 1M 컨텍스트,
#       relative attention + short convolution + shared expert sinks.
#
# ⚠️ NVFP4 체크포인트를 쓰는 이유: BF16 원본(thinkingmachines/Inkling)은
#    1773.9 GiB로 B200 8장 예산(1432 GiB)을 넘어 단일 노드에 안 들어갑니다.
#    레시피의 기본 model_id 자체가 thinkingmachines/Inkling-NVFP4(551.3 GiB)이므로
#    이것이 우회가 아니라 정석 경로입니다. vram_minimum_gb = 651.
#    NVFP4는 routed MoE expert matmul만 4-bit(group size 16)이고 attention, norm,
#    sconv, shared expert, router, embedding, layer 0~1 dense MLP는 BF16입니다.
#    Blackwell은 FP4 텐서 코어가 네이티브라 이 체크포인트에 유리합니다
#    (Hopper에서는 MoE 커널이 BF16으로 on-the-fly 역양자화합니다).
#
# 플래그별 이유 (출처: YAML의 어느 항목에서 왔는지 표시)
#   [base_args]  --trust-remote-code
#   [base_args]  --tokenizer-mode inkling        Inkling 전용 tokenizer
#   [base_env]   VLLM_USE_V2_MODEL_RUNNER=1      레시피가 요구하는 실행 경로
#   [variant]    --kernel-config.enable_flashinfer_autotune=False
#                오토튠을 끕니다. 레시피가 NVFP4 변형에 지정한 값입니다.
#   [variant]    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1
#   [features]   --tool-call-parser inkling, --enable-auto-tool-choice
#   [features]   --reasoning-parser inkling
#
# MTP 추측 디코딩은 opt-in입니다.
#
# ⚠️ draft 토큰 수가 레시피와 다릅니다. 레시피는 Blackwell에 8을 지정하고
#    (Inkling은 MTP 헤드를 8개 체인으로 달고 있어 이론상 한 스텝에 9토큰),
#    performance_headline도 "380 tok/s/user with MTP8 (mean acceptance length 4.5)
#    and 140 tok/s/user without MTP on 4× GB200"입니다. 하지만 vLLM 0.26.0은
#    이를 거부합니다(실측):
#      pydantic ValidationError: Inkling MTP currently supports exactly one
#      speculative token
#    그래서 기본값을 1로 둡니다. 레시피의 2.7배 주장은 draft 8 기준이므로
#    draft 1에서는 그만큼 나오지 않습니다(실측 결과는 benchmark.md 참고).
#    vLLM이 다중 draft를 지원하면 NUM_SPEC_TOKENS=8로 올려 재측정하세요.
#
# 지금까지 실측한 GLM-5.2(draft 5), V4-Pro(draft 2), MiMo(draft 1)에서는
# 단일 요청 이득 / 동시성 32 손해의 트레이드오프가 일관되게 나타났고,
# draft가 짧을수록 양쪽이 모두 작아졌습니다. SPEC_DECODING으로 분리해 측정합니다.
#
# ⚠️ 레시피에 nightly_required: true가 있습니다. min_vllm_version이 0.26.0이고
#    우리가 0.26.0 stable이라 먼저 stable로 시도합니다(실측 결과는 README 참고).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Inkling-NVFP4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"  # vLLM 0.26.0은 Inkling MTP에 1만 허용

SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}")
fi

source .venv/bin/activate

# 기동 전 사전 점검 (deep_gemm 부재, flashinfer 버전 불일치 등).
# 왜: uv sync를 다시 돌리면 소스 빌드한 deep_gemm이 제거되고, 그 상태로
# 기동하면 FP8 경로가 느린 커널로 조용히 폴백해 벤치마크가 왜곡됩니다.
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_USE_V2_MODEL_RUNNER=1
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1

exec vllm serve "$MODEL_DIR" \
  --served-model-name inkling-nvfp4 \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --tokenizer-mode inkling \
  --kernel-config.enable_flashinfer_autotune=False \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  --tool-call-parser inkling \
  --enable-auto-tool-choice \
  --reasoning-parser inkling \
  "${extra_args[@]}"
