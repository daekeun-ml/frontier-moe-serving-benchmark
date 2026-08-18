#!/usr/bin/env bash
# Serve Ring-2.6-1T on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Source: official vLLM recipe YAML.
#   https://github.com/vllm-project/recipes/blob/main/models/inclusionAI/Ring-2.6-1T.yaml
#   https://recipes.vllm.ai/inclusionAI/Ring-2.6-1T
#
# Model: 1T total / 50B active (BailingMoeV2_5), 80 layers, hybrid linear and
#       MLA attention, 128K context, and compressed-tensors FP8. This is a
#       thinking-only model that emits <think>...</think> traces directly.
#
# The recipe intentionally specifies few arguments. base_args contains only
# --trust-remote-code and --tensor-parallel-size 8, while features is empty
# with no tool-calling or reasoning parser. The recipe therefore leaves
# --reasoning-parser unset, and <think> tags remain in content. REASONING_PARSER
# is exposed below for experiments.
#
# vLLM version: min_vllm_version 0.20.2. The recipe explains:
# "vLLM 0.20.1 shipped the BailingMoeV2.5 MLA RoPE fix (vllm#41185) that is
#  load-bearing for this architecture." vLLM 0.26.0 includes the fix.
#
# vram_minimum_gb is 1200, below 1432 GiB on 8xB200. The recipe gives B300 and
# MI300X/MI355X examples but does not mention B200. See the README for results.
#
# Context: config.json max_position_embeddings and the recipe context_length
# are both 131072. This model does not use a 1M context.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Ring-2.6-1T}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"

# No parser is configured by default because the recipe specifies none. Set
# REASONING_PARSER=<name> to split <think> content into reasoning_content.
REASONING_PARSER="${REASONING_PARSER:-}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
[ -n "$REASONING_PARSER" ] && extra_args+=(--reasoning-parser "$REASONING_PARSER")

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
  --served-model-name ring-2.6-1t \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  "${extra_args[@]}"
