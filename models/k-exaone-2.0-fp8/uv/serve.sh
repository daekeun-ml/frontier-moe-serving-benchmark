#!/usr/bin/env bash
# Serve K-EXAONE 2.0 750B-A37B FP8 on 8xB200 183 GiB with full-mesh NVLink.
# Native uv path.
#
# Source: model README.
#   https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B
#
# Model: 750B total / 37B active (LG AI Research), 78 layers, 262144 context,
#       top-8 experts, MTP 1 layer.
#
# Variant: FP8 (700.4 GiB / 39 shards).
# Measured calculation for four variants against 1432.5 GiB on 8xB200:
#
#   Variant  Weights        Total share   KV headroom at util 0.90
#   BF16     1395.8 GiB     97.4%         -106.6 GiB  weights alone do not fit
#   DSpark   1399.5 GiB     97.7%         -110.3 GiB  same, and unsupported by vLLM
#   FP8       700.4 GiB     48.9%         +588.8 GiB  this variant
#   NVFP4     490.2 GiB     34.2%         +799.0 GiB  also measured in ../k-exaone-2.0-nvfp4
#
# Even at utilization 0.99, BF16 leaves only 22 GiB for KV and cannot
# accommodate activations and CUDA graphs. The README documents BF16 on 16xH200
# across two nodes with 2256 GiB. DSpark is BF16 plus five MTP layers, and the
# README states:
# "Currently, serving K-EXAONE 2.0 with DSpark is not supported on vLLM."
#
# Differences from the README, which targets two nodes and 16 GPUs:
#
#   README                               Here
#   --tensor-parallel-size 16         -> 8        single node
#   --nnodes 2 --node-rank ...        -> removed  single node
#   --master-addr $HEAD_IP            -> removed  single node
#   --distributed-executor-backend mp -> removed  default is sufficient for TP8
#   --max-num-seqs 256                -> 32       align benchmark conditions
#   git+ fork installation            -> nightly wheel, as explained below
#
# Kept as documented: --reasoning-parser qwen3, --tool-call-parser qwen3_xml,
#   --enable-auto-tool-choice, --gpu-memory-utilization 0.9,
#   MTP draft 4 (--speculative_config)
#
# Why the forks are unnecessary: the README recommends git+ vLLM and
# Transformers forks, but measured validation on 2026-08-09 found:
#   - Upstream main already includes lowercase ExaoneMoeForCausalLM. A nightly
#     wheel resolves it; git+ spends 30-60 minutes compiling CUDA kernels.
#   - Released Transformers 5.14.1 reads ExaoneMoeConfig directly.
# See this directory's pyproject.toml comments for details.
#
# B200 caveat: the README warns under SGLang:
#    "If you are using NVIDIA B200 GPUs, please add --disable-prefill-cuda-graph
#     to prevent issues with model generation collapse."
# vLLM has no identically named flag. Its equivalent is to exclude prefill
# through cudagraph_mode, so FULL_DECODE_ONLY is the default: capture decode
# only and run prefill eagerly. If correctness output collapses, compare with
# CUDAGRAPH_MODE=FULL_AND_PIECEWISE.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/K-EXAONE-2.0-750B-A37B-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# The README uses four drafts, but this checkpoint has one MTP layer:
# num_nextn_predict_layers=1 and only mtp.layers.0. Measured acceptance remained
# 0.0% regardless of draft count, so MTP is effectively inactive. Four drafts
# lose more than one in S1 (-21.6% versus -11.3%), so the default matches the
# layer count at one. Benchmarks favor disabling MTP; see benchmark.md.
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
# Avoid B200 generation collapse as explained above.
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
# MoE backend. auto-selected flashinfer_trtllm fails on this model:
#   ValueError: gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only
#   supported for Fp8QuantizationType.MxFp8 in FP8 block scale MoE.
# That kernel does not accept K-EXAONE's SwiGLU activation parameters.
MOE_BACKEND="${MOE_BACKEND:-deep_gemm}"

# Benchmark and experiment switches.
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"

extra_args=()
[ "$BENCH_MODE" = "1" ] && extra_args+=(--no-enable-prefix-caching)
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}")
fi

source .venv/bin/activate

# Preflight checks for missing deep_gemm and FlashInfer version mismatches.
VENV_PY="$SCRIPT_DIR/.venv/bin/python" NEEDS_DEEPGEMM=1 \
  bash "$SCRIPT_DIR/../../../scripts/preflight.sh" || exit 1

# CUDA_HOME is required at runtime because deep_gemm finds nvcc during import.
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
