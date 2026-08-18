#!/usr/bin/env bash
# Serve A.X K2 FP8 on 8xB200 183 GiB with full-mesh NVLink. Native uv path.
#
# Source: model card.
#   https://huggingface.co/skt/A.X-K2
#   https://github.com/SKT-AI/A.X-K2
#
# Model: 688B total / 33B active (SK Telecom), 61 layers (1 dense + 60 MoE),
#       256 routed experts plus one shared expert, top-8, 262144 context with
#       YaRN factor 2.0, MLA + Sparse Gated Attention, Gated Norm, and native
#       FP8 training. It was produced under the Korean government's Sovereign
#       AI project and is licensed Apache-2.0.
#
# Variant: FP8 (646.7 GiB / 346 shards).
# This is the only variant. The checkpoint was trained natively in MXFP8 E4M3
# rather than post-quantized, and ships as block-scaled FP8 with
# weight_block_size [128,128]. Weights use 45.1% of 1432.5 GiB on 8xB200,
# leaving ample KV headroom.
#
# vLLM support: backported because upstream lacks it.
# Upstream main did not register AXK2ForCausalLM as of 2026-08-10. It provides
# only AXK1ForCausalLM, whose MLA implementation hardcodes indexer=None and
# is_sparse=False and cannot represent A.X K2's Sparse Gated Attention or
# Gated Norm. Forcing the checkpoint onto AXK1 produces incorrect output
# without necessarily raising an error.
#
# The model card points to the SKT-AI/vllm fork, upstream v0.23.0 plus A.X K2
# support. This repository backports only that support into 0.26.0 through
# scripts/patch-axk2-support.sh. The other seven models were measured on
# 0.26.0; using v0.23.0 would mix a three-release engine difference into the
# model comparison.
#
# Differences from the model card:
#   Model card                    Here
#   --tensor-parallel-size <N> -> 8              single 8xB200 node
#   max-num-seqs unspecified   -> 32             align benchmark conditions
#   max-model-len default 256K -> 131072         align benchmark conditions
#   SKT-AI/vllm fork           -> 0.26.0 + backport, as explained above
#
# Kept from the card: --tool-call-parser hermes and
# --reasoning-parser deepseek_v3. The card specifies deepseek_v3 because it
# reads enable_thinking from chat_template_kwargs per call. deepseek_r1 would
# classify an entire non-thinking response as reasoning.
#
# Why --trust-remote-code is absent: the backported axk2.py is registered
# in-tree, so remote code is unnecessary. The card makes the same point for
# its fork.
#
# No MTP: config sets num_nextn_predict_layers=0. The model has no speculative
# decoding path and is excluded from spec on/off comparisons.
#
# First startup is kernel-bound, as noted by the card: DeepGEMM warmup plus
# FlashInfer JIT. flashinfer-jit-cache reduces the latter.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/A.X-K2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# Use deep_gemm for block-scaled FP8. K-EXAONE showed that auto-selected
# flashinfer_trtllm can fail for block-scaled FP8 MoE, so select explicitly.
MOE_BACKEND="${MOE_BACKEND:-deep_gemm}"

BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)

source .venv/bin/activate

# Preflight checks for missing deep_gemm, FlashInfer version mismatches, and a
# missing axk2 backport. uv sync reinstalls vLLM and removes the backport,
# causing startup to fail with "AXK2ForCausalLM is not supported."
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 NEEDS_AXK2=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

# CUDA_HOME is required at runtime because deep_gemm finds nvcc during import.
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
