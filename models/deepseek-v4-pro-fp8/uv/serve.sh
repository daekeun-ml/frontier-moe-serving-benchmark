#!/usr/bin/env bash
# Serve DeepSeek-V4-Pro on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Based on the official vLLM recipe. The web page shows only an MI355X (ROCm)
# code block, so exact CUDA arguments come from the source YAML:
#   https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4-Pro.yaml
#   https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro
#
# 8xB200 is absent from the recipe's "Recommended deployments" list, which
# names only B300, H200, MI355X, and GB200 NVL4. It is still justified because:
#      - the YAML declares a Blackwell hardware_override
#        (--attention_config.use_fp4_indexer_cache=True)
#      - the default variant requires 960 GiB, below 1432 GiB on 8xB200
#      - default_strategy is single_node_tep and permits max_gpus 8
# This is an unlisted configuration that satisfies the requirements. See the
# README for measured results.
#
# Flag rationale, with source YAML section:
#   [base_args]  --trust-remote-code           custom DeepseekV4ForCausalLM architecture
#   [base_args]  --kv-cache-dtype fp8          reduce KV memory
#   [base_args]  --block-size 256              recommended for the V4 family
#   [features]   --tokenizer-mode deepseek_v4  V4-specific tokenizer/chat template
#   [features]   --tool-call-parser deepseek_v4, --enable-auto-tool-choice
#   [features]   --reasoning-parser deepseek_v4
#   [strategy single_node_tep] --tensor-parallel-size 8 --enable-expert-parallel
#                TP must equal the GPU count to avoid OOM from dense-layer
#                replication. TP shards dense layers; EP shards experts.
#   [strategy]   --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}'
#   [hw blackwell] --attention_config.use_fp4_indexer_cache=True
#                Store the sparse-attention indexer cache in FP4. This is
#                Blackwell-specific and absent from the web-page prose.
#   [variant default + blackwell] --moe-backend deep_gemm_mega_moe
#                FP8-only MoE mega-kernel; the NVFP4 variant cannot use it.
#                DeepGEMM must be installed, which setup.sh builds.
#
# MTP is opt-in and drafts two tokens, versus five for GLM-5.2. It defaults off
# because GLM-5.2 measurements improved 107% for one request but reversed to a
# 69% loss at concurrency 32. Set SPEC_DECODING=1 for single-user latency.
#
# MAX_MODEL_LEN defaults to 131072. The recipe uses 200000 on H200, while Think
# Max requires at least 393216. Validate startup at 131072, inspect the KV
# budget, and then increase it. Use 393216 or more for Think Max.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/DeepSeek-V4-Pro}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"

# Benchmark and experiment switches; defaults follow the recipe:
#   SPEC_DECODING=1  Enable MTP with two draft tokens.
#   BENCH_MODE=1     Disable prefix caching for benchmark integrity.
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-2}"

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
