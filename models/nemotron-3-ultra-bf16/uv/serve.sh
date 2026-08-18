#!/usr/bin/env bash
# Serve NVIDIA Nemotron-3-Ultra-550B-A55B BF16 on 8xB200. Native uv path.
#
# Source: official vLLM recipe YAML.
#   https://github.com/vllm-project/recipes/blob/main/models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.yaml
#   https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
#
# Model: 550B total / 55B active, hybrid Transformer-Mamba MoE, 262144 context.
#       It is the only validated model here that mixes in Mamba/SSM layers.
#
# Two differences from other models in this repository:
#   1) The recipe declares hardware: b200: verified. This is the only model
#      officially verified on B200; others list only H200/B300/MI355X.
#   2) This is a 1044.1 GiB BF16 checkpoint. vram_minimum_gb is 1320, so it fits
#      in 1432 GiB on 8xB200 but leaves limited headroom. This likely explains
#      the recipe's --max-num-seqs 16 and utilization 0.90. For a smaller
#      footprint, set MODEL_DIR to the NVFP4 variant with vram_minimum_gb 330.
#
# Flag rationale, with source YAML section:
#   [base_args]  --trust-remote-code
#   [base_args]  --kv-cache-dtype fp8
#   [base_args]  --max-num-seqs 16              large BF16 weights constrain KV budget
#   [base_args]  --max-model-len 262144         native model context
#   [base_args]  --gpu-memory-utilization 0.90
#   [base_args]  --max-num-batched-tokens 32768
#   [base_args]  --enable-flashinfer-autotune   explicitly enabled by recipe
#                (Inkling disables it; the choice is model-specific)
#   [base_args]  --async-scheduling
#   [base_args]  --mamba-backend triton         select the Mamba layer kernel
#   [base_args]  --mamba-ssm-cache-dtype float32
#                Keep SSM state in FP32. KV is FP8, but recurrent state appears
#                more sensitive to precision.
#   [base_env]   VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
#                Estimate CUDA graph memory to avoid OOM during profiling when
#                headroom is limited.
#   [features]   --tool-call-parser qwen3_coder  reuse qwen3_coder because no
#                Nemotron-specific parser exists; this is the recipe value
#   [features]   --reasoning-parser nemotron_v3
#
# MTP drafts five tokens. Unusually, opt_in_features is empty, so spec_decoding
# is not opt-in and appears in the launch example. Measurements elsewhere show
# speculative decoding loses throughput as concurrency rises, so
# SPEC_DECODING still separates both modes. The default follows the recipe and
# remains enabled.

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

# Default to 1 because the recipe does not make spec_decoding opt-in.
SPEC_DECODING="${SPEC_DECODING:-1}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}")
fi

source .venv/bin/activate

# Preflight checks for missing deep_gemm, FlashInfer version mismatches, and
# related issues. DeepGEMM is not required for this BF16 checkpoint.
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
