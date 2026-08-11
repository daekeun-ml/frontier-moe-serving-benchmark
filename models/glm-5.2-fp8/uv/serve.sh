#!/usr/bin/env bash
# GLM-5.2-FP8 서빙 (8×B200 183 GiB, NVLink 풀메시). uv 네이티브.
#
# 근거는 vLLM 공식 레시피 "FP8 on 8xB200 (full 1M context)" 항목을 따릅니다:
#   https://recipes.vllm.ai/zai-org/GLM-5.2
#
# 플래그별 이유
#   --tensor-parallel-size 8   weights 703.7 GiB는 B200 1장(183 GiB)에 못 들어감.
#                              TP8이면 GPU당 88 GiB. NVLink NV18 풀메시라 TP8
#                              all-reduce가 병목이 되지 않습니다(PCIe라면 달랐음).
#   --kv-cache-dtype fp8_e4m3  GLM-5.2는 KV가 무겁습니다. MLA latent를 78 layer
#                              전부 캐시하므로 FP8로 43.88 KiB/token, BF16이면 2배.
#                              1M 컨텍스트가 가능한 이유가 이 플래그입니다.
#   --max-num-seqs 32          레시피가 지정한 "1M을 맞추는 유일한 손잡이".
#                              KV 예산을 몇 개 시퀀스가 나눠 쓸지 정합니다.
#   --speculative-config.*     GLM-5.2의 MTP는 draft 5 토큰(5.1의 3에서 확장).
#                              acceptance rate 이슈는 vllm#45895에서 수정되어
#                              v0.24.0 이후 포함됩니다(우리는 0.26.0).
#   --tool-call-parser glm47   GLM-5.2 전용 파서가 없고 glm47을 재사용합니다.
#   --reasoning-parser glm45   같은 이유로 glm45.
#   VLLM_DEEP_GEMM_WARMUP=skip DeepGEMM JIT 워밍업을 건너뛰어 기동을 앞당깁니다.
#                              첫 몇 요청이 대신 커널을 컴파일합니다.
#
# MAX_MODEL_LEN 기본값을 131072로 둔 이유: 1M(1048576)은 레시피가 지원한다고
# 명시하지만 KV 43.88 KiB/token × 1M = 43.9 GiB/시퀀스입니다. 먼저 131K로 기동을
# 검증하고, KV 예산 로그를 보고 올리는 순서를 권합니다. 1M을 노리면
# MAX_MODEL_LEN=1048576으로 실행하세요.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/GLM-5.2-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"

# 벤치마크용 옵션 (기본은 꺼짐 = 프로덕션 설정)
#   BENCH_MODE=1        prefix caching을 끕니다. random 데이터셋이 공유하는
#                       앞부분이 캐시에 맞아 TTFT가 실제보다 좋게 나오는 것을 막습니다.
#                       vLLM 레시피도 벤치마크 시 이 플래그를 권합니다.
#   NO_SPEC_DECODING=1  MTP 추측 디코딩을 끕니다. MTP on/off 비교용.
BENCH_MODE="${BENCH_MODE:-0}"
NO_SPEC_DECODING="${NO_SPEC_DECODING:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$NO_SPEC_DECODING" != "1" ]; then
  extra_args+=(--speculative-config.method mtp)
  extra_args+=(--speculative-config.num_speculative_tokens "$NUM_SPEC_TOKENS")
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
  --served-model-name glm-5.2-fp8 \
  --tensor-parallel-size "$TP" \
  --kv-cache-dtype fp8_e4m3 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  "${extra_args[@]}" \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --enable-auto-tool-choice
