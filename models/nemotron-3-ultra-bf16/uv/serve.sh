#!/usr/bin/env bash
# NVIDIA Nemotron-3-Ultra-550B-A55B (BF16) 서빙 (8×B200). uv 네이티브.
#
# 근거: vLLM 공식 레시피 원본 YAML
#   https://github.com/vllm-project/recipes/blob/main/models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.yaml
#   https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
#
# 모델: 550B total / 55B active, **hybrid Transformer-Mamba MoE**, 262144 컨텍스트.
#       지금까지 검증한 모델 중 유일하게 Mamba(SSM) 레이어를 섞은 구조입니다.
#
# 이 저장소의 다른 모델과 다른 점 두 가지:
#   1) 레시피에 hardware: b200: verified 가 있습니다. B200이 공식 검증된 유일한
#      모델입니다(다른 모델들은 H200/B300/MI355X만 verified).
#   2) BF16 체크포인트입니다(1044.1 GiB). vram_minimum_gb = 1320으로 B200 8장
#      (1432 GiB)에 들어가지만 여유가 크지 않습니다. 레시피가 --max-num-seqs 16과
#      util 0.90을 쓰는 이유가 이것으로 보입니다.
#      더 작게 돌리려면 NVFP4 변형(vram_minimum_gb 330)이 있습니다:
#      MODEL_DIR을 NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4로 바꾸면 됩니다.
#
# 플래그별 이유 (출처: YAML의 어느 항목에서 왔는지 표시)
#   [base_args]  --trust-remote-code
#   [base_args]  --kv-cache-dtype fp8
#   [base_args]  --max-num-seqs 16              BF16 가중치가 커서 KV 예산이 빠듯합니다
#   [base_args]  --max-model-len 262144         모델의 네이티브 컨텍스트
#   [base_args]  --gpu-memory-utilization 0.90
#   [base_args]  --max-num-batched-tokens 32768
#   [base_args]  --enable-flashinfer-autotune   레시피가 명시적으로 켭니다
#                (Inkling은 반대로 끕니다 — 모델마다 다릅니다)
#   [base_args]  --async-scheduling
#   [base_args]  --mamba-backend triton         Mamba 레이어 커널 선택
#   [base_args]  --mamba-ssm-cache-dtype float32
#                SSM 상태를 FP32로 유지합니다. KV 캐시는 fp8인데 SSM 상태만 FP32인
#                이유는 recurrent state가 정밀도에 민감하기 때문으로 보입니다.
#   [base_env]   VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
#                CUDA 그래프 메모리를 추정으로 잡습니다. 여유가 적을 때 프로파일링
#                단계에서 OOM이 나는 것을 피하는 용도입니다.
#   [features]   --tool-call-parser qwen3_coder  Nemotron 전용 파서가 없어 qwen3_coder를
#                재사용합니다(레시피가 지정한 값입니다).
#   [features]   --reasoning-parser nemotron_v3
#
# MTP 추측 디코딩은 draft 5 토큰입니다. 특이하게 이 레시피는 opt_in_features가
# 비어 있어서 spec_decoding이 opt-in이 아닙니다(launch 예시에도 포함되어 있습니다).
# 다만 지금까지 실측에서 추측 디코딩은 동시성이 오르면 손해였으므로
# (models/glm-5.2-fp8/benchmark.md) 여기서도 SPEC_DECODING으로 분리해 양쪽을 측정합니다.
# 기본값은 레시피를 따라 켬(1)입니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-32768}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"

# 레시피가 spec_decoding을 opt-in으로 두지 않으므로 기본값이 1입니다.
SPEC_DECODING="${SPEC_DECODING:-1}"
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
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=0 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1

exec vllm serve "$MODEL_DIR" \
  --served-model-name nemotron-3-ultra \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --port "$PORT" \
  --enable-flashinfer-autotune \
  --async-scheduling \
  --mamba-backend triton \
  --mamba-ssm-cache-dtype float32 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --reasoning-parser nemotron_v3 \
  "${extra_args[@]}"
