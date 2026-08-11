#!/usr/bin/env bash
# K-EXAONE 2.0 750B-A37B (FP8) 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거: 모델 README
#   https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B
#
# 모델: 750B total / 37B active (LG AI Research), 78 layer, 262144 컨텍스트,
#       top-8 experts, MTP 1 layer.
#
# ── 변형 선택: FP8 (700.4 GiB / 39 shards) ────────────────────────────────
# 4가지 변형 중 FP8을 씁니다. B200 8장 = 1432.5 GiB 기준 실측 계산:
#
#   변형     weights     총메모리 대비   util 0.90 시 KV 여유
#   BF16     1395.8 GiB     97.4%       -106.6 GiB  ← 가중치조차 안 들어감
#   DSpark   1399.5 GiB     97.7%       -110.3 GiB  ← 위와 같고 vLLM 미지원
#   FP8       700.4 GiB     48.9%       +588.8 GiB  ← 이것
#   NVFP4     490.2 GiB     34.2%       +799.0 GiB  ← 함께 측정 (../k-exaone-2.0-nvfp4)
#
# BF16은 util을 0.99로 올려도 KV에 22 GiB만 남아 activation과 CUDA 그래프를
# 감당할 수 없습니다. README도 BF16을 H200 16장(2노드, 2256 GiB) 기준으로
# 안내합니다. DSpark는 BF16 + MTP layer 5개인데 README가 명시합니다 —
# "Currently, serving K-EXAONE 2.0 with DSpark is not supported on vLLM."
#
# ── README와 다르게 한 것 ─────────────────────────────────────────────────
# README는 2노드 16 GPU 기준이라 단일 노드에 맞게 바꿨습니다.
#
#   README                          여기
#   --tensor-parallel-size 16    →  8            단일 노드
#   --nnodes 2 --node-rank ...   →  제거          단일 노드
#   --master-addr $HEAD_IP       →  제거          단일 노드
#   --distributed-executor-backend mp → 제거      TP8 단일 노드에선 기본값으로 충분
#   --max-num-seqs 256           →  32           다른 5개 모델과 벤치마크 조건 통일
#   git+ 포크 설치               →  nightly wheel (아래 참고)
#
# 그대로 따른 것: --reasoning-parser qwen3, --tool-call-parser qwen3_xml,
#   --enable-auto-tool-choice, --gpu-memory-utilization 0.9,
#   MTP draft 4 (--speculative_config)
#
# ── 포크가 불필요한 이유 ──────────────────────────────────────────────────
# README는 vllm/transformers 포크를 git+로 설치하라고 안내하지만 둘 다
# 불필요합니다(2026-08-09 실측):
#   - upstream main에 소문자 ExaoneMoeForCausalLM 등록이 병합되어 nightly
#     wheel로 해결됩니다. git+ 설치는 CUDA 커널 소스 빌드라 30~60분 걸립니다.
#   - transformers 정식 5.14.1이 ExaoneMoeConfig를 그대로 읽습니다.
# 자세한 내용은 이 디렉터리의 pyproject.toml 주석을 보세요.
#
# ⚠️ B200 주의: README가 SGLang 항목에서 경고합니다 —
#    "If you are using NVIDIA B200 GPUs, please add --disable-prefill-cuda-graph
#     to prevent issues with model generation collapse."
#    vLLM에는 같은 이름의 옵션이 없습니다. 대응하는 것은 cudagraph_mode로
#    prefill 그래프를 빼는 것이라, 기본값을 FULL_DECODE_ONLY로 두었습니다
#    (decode만 그래프로 캡처 → prefill은 eager). 정답 검증에서 출력이 깨지면
#    이 설정이 듣고 있다는 뜻이고, CUDAGRAPH_MODE=FULL_AND_PIECEWISE로 바꿔
#    비교해볼 수 있습니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/K-EXAONE-2.0-750B-A37B-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# ⚠️ README는 4를 쓰지만 이 체크포인트는 MTP layer가 1개뿐입니다
# (config의 num_nextn_predict_layers=1, 텐서도 mtp.layers.0 하나).
# 이 변형은 draft 수와 무관하게 acceptance rate가 0.0%로 관측되어(실측) MTP가
# 사실상 동작하지 않습니다. draft 4는 draft 1보다 손실이 더 커서(S1 -21.6% 대
# -11.3%) layer 수와 맞춘 1을 기본값으로 씁니다. 벤치마크에서는 MTP를 끄는
# 편이 유리합니다(benchmark.md 참고).
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
# B200 생성 붕괴 회피용. 위 주석 참고.
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
# MoE 백엔드. auto가 고르는 flashinfer_trtllm은 이 모델에서 깨집니다(실측):
#   ValueError: gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only
#   supported for Fp8QuantizationType.MxFp8 in FP8 block scale MoE.
# K-EXAONE의 swiglu 활성화 파라미터를 그 커널이 받지 못합니다.
MOE_BACKEND="${MOE_BACKEND:-deep_gemm}"

# 벤치마크/실험용 스위치
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}")
fi

source .venv/bin/activate

# 기동 전 사전 점검 (deep_gemm 부재, flashinfer 버전 불일치 등).
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

# deep_gemm이 import 시점에 nvcc를 찾으므로 런타임에도 CUDA_HOME이 필요합니다.
export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_DEEP_GEMM_WARMUP=skip

exec vllm serve "$MODEL_DIR" \
  --served-model-name k-exaone-2.0-fp8 \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --port "$PORT" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_xml \
  --enable-auto-tool-choice \
  --moe-backend "$MOE_BACKEND" \
  "${extra_args[@]}" \
  --compilation-config "{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\"}"
