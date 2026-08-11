#!/usr/bin/env bash
# Ring-2.6-1T 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거: vLLM 공식 레시피 원본 YAML
#   https://github.com/vllm-project/recipes/blob/main/models/inclusionAI/Ring-2.6-1T.yaml
#   https://recipes.vllm.ai/inclusionAI/Ring-2.6-1T
#
# 모델: 1T total / 50B active (BailingMoeV2_5), 80 layers,
#       hybrid linear + MLA attention, 128K 컨텍스트, compressed-tensors FP8.
#       thinking 전용 모델로 <think>...</think> 트레이스를 직접 냅니다.
#
# 레시피가 인자를 거의 지정하지 않는 점이 특징입니다. base_args는
# --trust-remote-code와 --tensor-parallel-size 8뿐이고 features가 비어 있습니다
# (tool_calling / reasoning 파서 항목이 없음). 즉 --reasoning-parser를 붙이지
# 않는 것이 레시피의 구성이고, <think> 태그는 content에 그대로 들어옵니다.
# REASONING_PARSER 환경변수로 시험해볼 수 있게 해두었습니다(아래 참고).
#
# vLLM 버전: min_vllm_version 0.20.2. 레시피가 이유를 밝힙니다 —
# "vLLM 0.20.1 shipped the BailingMoeV2.5 MLA RoPE fix (vllm#41185) that is
#  load-bearing for this architecture". 우리는 0.26.0이라 포함되어 있습니다.
#
# vram_minimum_gb = 1200 < 1432 GiB (B200 8장). 레시피는 B300과 MI300X/MI355X를
# 예시로 들지만 B200은 언급이 없습니다(실측 결과는 README 참고).
#
# 컨텍스트: config.json의 max_position_embeddings가 131072이고 레시피의
# context_length도 131072입니다. 다른 모델들처럼 1M이 아닙니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Ring-2.6-1T}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"

# 레시피가 파서를 지정하지 않으므로 기본은 끔입니다. 켜서 <think>를
# reasoning_content로 분리하고 싶으면 REASONING_PARSER=<이름>으로 넘기세요.
REASONING_PARSER="${REASONING_PARSER:-}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
[ -n "$REASONING_PARSER" ] && extra_args+=(--reasoning-parser "$REASONING_PARSER")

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
  --served-model-name ring-2.6-1t \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  "${extra_args[@]}"
