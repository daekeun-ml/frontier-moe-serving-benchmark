#!/usr/bin/env bash
# Serve MiMo-V2.5-Pro on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Source: official vLLM recipe YAML.
#   https://github.com/vllm-project/recipes/blob/main/models/XiaomiMiMo/MiMo-V2.5-Pro.yaml
#   https://recipes.vllm.ai/XiaomiMiMo/MiMo-V2.5-Pro
#
# Model: 1.02T total / 42B active, 70 layers (1 dense + 69 MoE),
#       384 routed experts (top-8), hybrid attention with full attention and
#       sliding-window 128 at a 6:1 ratio, native block-wise e4m3 128x128 FP8,
#       and a three-layer MTP head.
#
# The recipe verifies only 8xH200 and says "Stable vLLM does not yet support
# MiMo V2.5," recommending vllm/vllm-openai:mimov25-cu129. That statement dates
# to the recipe's 2026-04-27 publication with min_vllm_version 0.21.0. vLLM
# 0.26.0 registers MiMoV2ForCausalLM, so this path tests stable. See the README
# for measured results. vram_minimum_gb is 1224, below 1432 GiB on 8xB200.
#
# Flag rationale, with source YAML section:
#   [base_args]  --trust-remote-code            custom MiMoV2ForCausalLM architecture
#   [base_args]  --generation-config vllm       use vLLM sampling defaults
#                instead of checkpoint generation_config.json, as specified
#                by the recipe
#   [variant]    --tensor-parallel-size 8       962.4 GiB cannot fit one 183 GiB GPU
#   [variant]    --gpu-memory-utilization 0.95  recipe value, above default 0.9
#   [variant]    --max-model-len auto           let vLLM fit context to the KV
#                budget. Set MAX_MODEL_LEN=131072 to fix a context length.
#   [features]   --tool-call-parser mimo, --enable-auto-tool-choice
#   [features]   --reasoning-parser mimo
#
# MTP is opt-in and drafts one token. It defaults off because GLM-5.2 with five
# drafts and V4-Pro with two were more than twice as fast for one request but
# 60-70% slower at concurrency 32. Set SPEC_DECODING=1 for single-request
# latency. The recipe claims approximately 3x output speed with MTP.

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

# Benchmark and experiment switches; defaults follow the recipe.
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}")
fi

source .venv/bin/activate

# Preflight checks for missing deep_gemm, FlashInfer version mismatches, and
# related issues. A later uv sync removes source-built deep_gemm; startup would
# then silently use a slower FP8 kernel and distort benchmarks.
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

# CUDA_HOME is required at runtime because deep_gemm finds nvcc during import.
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
