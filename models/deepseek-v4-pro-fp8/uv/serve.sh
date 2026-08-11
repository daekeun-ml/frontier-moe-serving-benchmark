#!/usr/bin/env bash
# DeepSeek-V4-Pro 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거는 vLLM 공식 레시피입니다. 다만 웹 페이지의 코드 블록은 MI355X(ROCm) 예시뿐이라
# CUDA용 정확한 인자는 레시피 원본 YAML에서 가져왔습니다:
#   https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4-Pro.yaml
#   https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro
#
# ⚠️ B200 8장은 레시피의 "Recommended deployments" 목록에 없습니다
#    (B300 / H200 / MI355X / GB200 NVL4만 있음). 그래도 시도하는 근거는:
#      - YAML에 blackwell hardware_override가 명시되어 있음
#        (--attention_config.use_fp4_indexer_cache=True)
#      - default variant의 vram_minimum_gb = 960 < 1432 GiB (B200 8장)
#      - default_strategy가 single_node_tep이고 max_gpus 8을 허용
#    즉 "지원 목록에 없지만 요구사항은 충족"입니다. 실측 결과는 README를 보세요.
#
# 플래그별 이유 (출처: YAML의 어느 항목에서 왔는지 표시)
#   [base_args]  --trust-remote-code           커스텀 아키텍처(DeepseekV4ForCausalLM)
#   [base_args]  --kv-cache-dtype fp8          KV 절감
#   [base_args]  --block-size 256              V4 계열 권장값
#   [features]   --tokenizer-mode deepseek_v4  V4 전용 tokenizer/chat template
#   [features]   --tool-call-parser deepseek_v4, --enable-auto-tool-choice
#   [features]   --reasoning-parser deepseek_v4
#   [strategy single_node_tep] --tensor-parallel-size 8 --enable-expert-parallel
#                TP가 GPU 수와 같아야 dense layer 복제로 인한 OOM을 피합니다.
#                TP는 dense를, EP는 expert를 쪼갭니다.
#   [strategy]   --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}'
#   [hw blackwell] --attention_config.use_fp4_indexer_cache=True
#                sparse attention indexer 캐시를 FP4로 둡니다. Blackwell 전용이고
#                웹 페이지 산문에는 없는 항목입니다.
#   [variant default + blackwell] --moe-backend deep_gemm_mega_moe
#                FP8 전용 MoE 메가커널. NVFP4 변형은 이걸 못 씁니다.
#                DeepGEMM이 설치되어 있어야 합니다(setup.sh가 빌드).
#
# MTP 추측 디코딩은 opt-in이고 **draft 2 토큰**입니다(GLM-5.2는 5).
# 기본값을 끔으로 둔 이유: GLM-5.2 실측에서 MTP가 단일 요청은 +107%인데 동시성
# 32에서는 -69%로 역전됐습니다(models/glm-5.2-fp8/benchmark.md). 단일 사용자 지연에
# 최적화하려면 SPEC_DECODING=1로 켜세요.
#
# MAX_MODEL_LEN 기본값 131072의 의미: 레시피는 H200에서 200000을 쓰고 Think Max
# 모드는 393216 이상을 요구합니다. 먼저 131072로 기동을 검증하고 KV 예산 로그를
# 보고 올리는 순서를 권합니다. Think Max를 쓰려면 MAX_MODEL_LEN=393216 이상.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/DeepSeek-V4-Pro}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"

# 벤치마크/실험용 스위치 (기본은 레시피 권장 구성)
#   SPEC_DECODING=1  MTP 추측 디코딩(draft 2)을 켭니다.
#   BENCH_MODE=1     prefix caching을 끕니다(벤치마크 정확도).
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-2}"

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
  --served-model-name deepseek-v4-pro \
  --tensor-parallel-size "$TP" \
  --enable-expert-parallel \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --block-size 256 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --attention_config.use_fp4_indexer_cache=True \
  --moe-backend deep_gemm_mega_moe \
  "${extra_args[@]}" \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}'
