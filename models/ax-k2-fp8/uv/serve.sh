#!/usr/bin/env bash
# A.X K2 (FP8) 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거: 모델 카드
#   https://huggingface.co/skt/A.X-K2
#   https://github.com/SKT-AI/A.X-K2
#
# 모델: 688B total / 33B active (SK Telecom), 61 layer (1 dense + 60 MoE),
#       256 routed + 1 shared expert, top-8, 262144 컨텍스트(YaRN factor 2.0),
#       MLA + Sparse Gated Attention, Gated Norm, native FP8 학습.
#       한국 정부 Sovereign AI 프로젝트 산출물이고 Apache-2.0입니다.
#
# ── 변형 선택: FP8 (646.7 GiB / 346 shards) ────────────────────────────────
# 단일 변형입니다. 이 체크포인트는 사후 양자화가 아니라 FP8(MXFP8 E4M3)로
# 처음부터 학습되어 block-scaled FP8로 배포됩니다(weight_block_size [128,128]).
# B200 8장 = 1432.5 GiB 기준 가중치 45.1%로 KV에 여유가 큽니다.
#
# ── ⚠️ vLLM 지원: upstream에 없어 이식했습니다 ─────────────────────────────
# upstream vLLM에는 AXK2ForCausalLM이 등록되어 있지 않습니다(2026-08-10 main
# 기준). AXK1ForCausalLM만 있는데, 그 MLA 구현은 indexer=None, is_sparse=False로
# 고정되어 A.X K2의 Sparse Gated Attention과 Gated Norm을 표현하지 못합니다.
# 억지로 AXK1에 매핑하면 오류 없이 출력이 틀립니다.
#
# 모델 카드는 SKT-AI/vllm 포크(upstream v0.23.0 + A.X K2 지원)를 안내하지만,
# 그 지원분만 0.26.0에 이식해서 씁니다(scripts/patch-axk2-support.sh).
# 이유: 이 저장소의 다른 7개가 0.26.0에서 측정한 값이라, v0.23.0에서 재면
# vLLM 3개 릴리스 차이가 모델 차이와 섞여 비교가 불가능합니다.
#
# ── 카드와 다르게 한 것 ───────────────────────────────────────────────────
#   카드                          여기
#   --tensor-parallel-size <N>  →  8            B200 8장 단일 노드
#   (max-num-seqs 미지정)       →  32           다른 모델과 벤치마크 조건 통일
#   (max-model-len 미지정=256K) →  131072       다른 모델과 조건 통일
#   SKT-AI/vllm 포크            →  0.26.0 + 이식 (위 참고)
#
# 그대로 따른 것: --tool-call-parser hermes, --reasoning-parser deepseek_v3.
#   deepseek_v3를 쓰는 이유는 카드가 명시합니다. 요청의 chat_template_kwargs에서
#   enable_thinking을 읽어 per-call로 thinking 모드를 판정합니다. deepseek_r1은
#   non-thinking 응답 전체를 reasoning으로 분류해버립니다.
#
# --trust-remote-code가 없는 이유: 이식한 axk2.py가 in-tree로 등록되므로
#   원격 코드가 필요하지 않습니다(카드도 포크 기준으로 같은 설명을 합니다).
#
# MTP 없음: config의 num_nextn_predict_layers=0입니다. 이 모델은 추측 디코딩
#   경로가 없어 spec on/off 비교 대상이 아닙니다(runner의 spec_switch=None).
#
# 첫 기동은 커널 작업이 지배합니다(카드도 명시). DeepGEMM warmup과 FlashInfer
#   JIT이고, flashinfer-jit-cache로 후자를 줄였습니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/A.X-K2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# 블록 스케일 FP8이라 deep_gemm 경로를 씁니다. auto가 고르는 flashinfer_trtllm이
# FP8 block scale MoE에서 깨지는 사례가 K-EXAONE에서 관측되어 명시합니다.
MOE_BACKEND="${MOE_BACKEND:-deep_gemm}"

BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)

source .venv/bin/activate

# 기동 전 사전 점검 (deep_gemm 부재, flashinfer 버전 불일치, axk2 이식 누락).
# 왜: uv sync를 다시 돌리면 vllm이 재설치되어 이식분이 사라지고, 그 상태로
# 기동하면 "AXK2ForCausalLM is not supported"로 실패합니다.
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 NEEDS_AXK2=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

# deep_gemm이 import 시점에 nvcc를 찾으므로 런타임에도 CUDA_HOME이 필요합니다.
export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_DEEP_GEMM_WARMUP=skip

exec vllm serve "$MODEL_DIR" \
  --served-model-name ax-k2-fp8 \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --port "$PORT" \
  --tool-call-parser hermes \
  --reasoning-parser deepseek_v3 \
  --enable-auto-tool-choice \
  --moe-backend "$MOE_BACKEND" \
  "${extra_args[@]}"
