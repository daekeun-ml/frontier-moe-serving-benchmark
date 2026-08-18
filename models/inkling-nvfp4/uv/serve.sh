#!/usr/bin/env bash
# Serve Inkling-NVFP4 on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Source: official vLLM recipe YAML.
#   https://github.com/vllm-project/recipes/blob/main/models/thinkingmachines/Inkling.yaml
#   https://recipes.vllm.ai/thinkingmachines/Inkling
#
# Model: 975B total / 41B active (Thinking Machines Lab), natively multimodal
#       with text/image/audio input and text output, 1M context,
#       relative attention + short convolution + shared expert sinks.
#
# Why use NVFP4: the BF16 source checkpoint, thinkingmachines/Inkling, is
# 1773.9 GiB and exceeds the 1432 GiB budget on 8xB200. The recipe itself
# defaults to thinkingmachines/Inkling-NVFP4 at 551.3 GiB, so this is the
# standard path rather than a workaround. vram_minimum_gb is 651. Only routed
# MoE expert matmuls use 4-bit NVFP4 with group size 16. Attention, norms,
# short convolution, shared experts, router, embeddings, and dense MLPs in
# layers 0-1 remain BF16. Blackwell provides native FP4 tensor cores; Hopper
# dequantizes the MoE kernel to BF16 on the fly.
#
# Flag rationale, with source YAML section:
#   [base_args]  --trust-remote-code
#   [base_args]  --tokenizer-mode inkling        Inkling-specific tokenizer
#   [base_env]   VLLM_USE_V2_MODEL_RUNNER=1      execution path required by recipe
#   [variant]    --kernel-config.enable_flashinfer_autotune=False
#                Disable autotuning as specified for the NVFP4 variant.
#   [variant]    FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1
#   [features]   --tool-call-parser inkling, --enable-auto-tool-choice
#   [features]   --reasoning-parser inkling
#
# MTP speculative decoding is opt-in.
#
# The draft count differs from the recipe. The recipe specifies eight on
# Blackwell. Inkling chains eight MTP heads and can theoretically emit nine
# tokens per step. Its performance headline says "380 tok/s/user with MTP8
# (mean acceptance length 4.5) and 140 tok/s/user without MTP on 4x GB200."
# vLLM 0.26.0 rejects that configuration:
#      pydantic ValidationError: Inkling MTP currently supports exactly one
#      speculative token
# Therefore the default is one. The recipe's 2.7x claim is based on eight
# drafts and does not apply to one draft. See benchmark.md for measured results.
# Rerun with NUM_SPEC_TOKENS=8 when vLLM supports multiple Inkling drafts.
#
# GLM-5.2 with five drafts, V4-Pro with two, and MiMo with one consistently
# traded single-request gains for losses at concurrency 32. Both effects shrank
# with shorter drafts. SPEC_DECODING separates the two configurations here.
#
# The recipe declares nightly_required: true, but min_vllm_version is 0.26.0.
# This path tries stable 0.26.0 first. See the README for measured results.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Inkling-NVFP4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"  # vLLM 0.26.0 allows one Inkling MTP draft.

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

export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_USE_V2_MODEL_RUNNER=1
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1

exec vllm serve "$MODEL_DIR" \
  --served-model-name inkling-nvfp4 \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --tokenizer-mode inkling \
  --kernel-config.enable_flashinfer_autotune=False \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --port "$PORT" \
  --tool-call-parser inkling \
  --enable-auto-tool-choice \
  --reasoning-parser inkling \
  "${extra_args[@]}"
