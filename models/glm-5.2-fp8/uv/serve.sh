#!/usr/bin/env bash
# Serve GLM-5.2-FP8 on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Based on the official vLLM recipe "FP8 on 8xB200 (full 1M context)":
#   https://recipes.vllm.ai/zai-org/GLM-5.2
#
# Flag rationale:
#   --tensor-parallel-size 8   The 703.7 GiB weights do not fit on one 183 GiB
#                              B200. TP8 uses about 88 GiB per GPU. Full-mesh
#                              NVLink NV18 keeps TP8 all-reduce from becoming
#                              the bottleneck; PCIe would behave differently.
#   --kv-cache-dtype fp8_e4m3  GLM-5.2 has a large KV footprint. Caching MLA
#                              latents across all 78 layers costs 43.88 KiB per
#                              token in FP8 and twice that in BF16. This flag
#                              makes a 1M context possible.
#   --max-num-seqs 32          The recipe calls this the only control that makes
#                              1M fit. It determines how many sequences share
#                              the KV budget.
#   --speculative-config.*     GLM-5.2 MTP drafts five tokens, up from three in
#                              5.1. The acceptance-rate issue was fixed by
#                              vllm#45895 and is present from v0.24.0 onward.
#   --tool-call-parser glm47   No GLM-5.2-specific parser exists; reuse glm47.
#   --reasoning-parser glm45   Reuse glm45 for the same reason.
#   VLLM_DEEP_GEMM_WARMUP=skip Skip DeepGEMM JIT warmup to start sooner. The
#                              first few requests compile the kernels instead.
#
# Why MAX_MODEL_LEN defaults to 131072: the recipe supports 1M (1048576), but
# 43.88 KiB per token at 1M consumes 43.9 GiB per sequence. Validate startup at
# 131K first, inspect the KV-budget log, and then increase it. Set
# MAX_MODEL_LEN=1048576 for the full 1M context.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/GLM-5.2-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-5}"

# Benchmark options, disabled by default for production:
#   BENCH_MODE=1        Disable prefix caching so shared random-dataset prefixes
#                       cannot produce unrealistically good TTFT. The vLLM
#                       recipe also recommends this flag for benchmarks.
#   NO_SPEC_DECODING=1  Disable MTP for on/off comparisons.
BENCH_MODE="${BENCH_MODE:-0}"
NO_SPEC_DECODING="${NO_SPEC_DECODING:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$NO_SPEC_DECODING" != "1" ]; then
  extra_args+=(--speculative-config.method mtp)
  extra_args+=(--speculative-config.num_speculative_tokens "$NUM_SPEC_TOKENS")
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
