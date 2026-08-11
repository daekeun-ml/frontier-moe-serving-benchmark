#!/usr/bin/env bash
# MiMo-V2.5-Pro 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거: vLLM 공식 레시피 원본 YAML
#   https://github.com/vllm-project/recipes/blob/main/models/XiaomiMiMo/MiMo-V2.5-Pro.yaml
#   https://recipes.vllm.ai/XiaomiMiMo/MiMo-V2.5-Pro
#
# 모델: 1.02T total / 42B active, 70 layers (1 dense + 69 MoE), 384 routed experts (top-8),
#       hybrid attention (full-attention + sliding-window 128, 6:1 비율),
#       네이티브 FP8 (block-wise e4m3 128×128), MTP 3-layer 헤드.
#
# ⚠️ 레시피는 H200 8장만 verified이고 "Stable vLLM does not yet support MiMo V2.5"라며
#    전용 이미지(vllm/vllm-openai:mimov25-cu129)를 권합니다. 다만 그 문구는 레시피
#    작성 시점(2026-04-27, min_vllm_version 0.21.0) 기준입니다. vLLM 0.26.0에는
#    MiMoV2ForCausalLM이 등록되어 있어 stable로 시도합니다(실측 결과는 README 참고).
#    vram_minimum_gb = 1224 < 1432 GiB (B200 8장)이라 메모리는 충족합니다.
#
# 플래그별 이유 (출처: YAML의 어느 항목에서 왔는지 표시)
#   [base_args]  --trust-remote-code            커스텀 아키텍처(MiMoV2ForCausalLM)
#   [base_args]  --generation-config vllm       체크포인트의 generation_config.json 대신
#                vLLM 기본 샘플링을 씁니다. 레시피가 명시한 값입니다.
#   [variant]    --tensor-parallel-size 8       weights 962.4 GiB는 1장(183 GiB)에 안 들어감
#   [variant]    --gpu-memory-utilization 0.95  레시피 지정값(기본 0.9보다 높임)
#   [variant]    --max-model-len auto           vLLM이 KV 예산에 맞춰 자동 결정.
#                레시피가 지정한 값이라 그대로 씁니다. 컨텍스트를 고정하려면
#                MAX_MODEL_LEN=131072 처럼 넘기세요.
#   [features]   --tool-call-parser mimo, --enable-auto-tool-choice
#   [features]   --reasoning-parser mimo
#
# MTP 추측 디코딩은 opt-in이고 **draft 1 토큰**입니다(레시피 spec_decoding).
# 기본값을 끔으로 둔 이유: GLM-5.2(draft 5)와 V4-Pro(draft 2) 실측에서 추측 디코딩이
# 단일 요청은 2배 이상 빠르지만 동시성 32에서는 60~70% 느려졌습니다
# (models/glm-5.2-fp8/benchmark.md). 단일 요청 지연에 최적화하려면 SPEC_DECODING=1.
# 참고로 레시피는 MTP로 "~3x output speed"를 주장합니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/MiMo-V2.5-Pro}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.95}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"

# 벤치마크/실험용 스위치 (기본은 레시피 권장 구성)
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

# deep_gemm이 import 시점에 nvcc를 찾으므로 런타임에도 CUDA_HOME이 필요합니다.
export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_DEEP_GEMM_WARMUP=skip

exec vllm serve "$MODEL_DIR" \
  --served-model-name mimo-v2.5-pro \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --generation-config vllm \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  --tool-call-parser mimo \
  --enable-auto-tool-choice \
  --reasoning-parser mimo \
  "${extra_args[@]}"
