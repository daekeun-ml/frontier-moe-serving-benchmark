#!/usr/bin/env bash
# Serve Inkling-NVFP4 on 8xB200. The default image is AWS DLC 0.26.0.
#
# See ../uv/serve.sh for flag rationale. This file documents container details.
#
# Image choice: the recipe declares nightly_required: true, but
# min_vllm_version is 0.26.0, matching stable here. Whether nightly is actually
# required is therefore unclear. AWS DLC 0.26.0 is the default so comparisons
# use the same engine as other models.
#
# Nightly investigation on 2026-08-08 with
# vLLM 0.26.1rc1.dev511+g700d39b55 found:
#   - scipy is absent. Inkling's vision tower requires it, and the uv path
#     failed for the same reason. DLC includes scipy 1.18.0.
#   - nvidia-cutlass-dsl is 4.6.0, affected by the FA4 SM100 split-KV bug in
#     vllm#51286.
# To test nightly, set IMAGE=vllm/vllm-openai:nightly and EXTRA_PIP="scipy".
#
# When the image includes flashinfer-jit-cache, startup avoids JIT. DLC 0.26.0
# includes version 0.6.14. Mount caches on the host for reuse across restarts.
#
# Why --privileged is present: the Inkling recipe includes it in the launch
# example. FLASH_ATTENTION_CUTE_DSL appears to need broader permissions for
# kernel compilation and profiling. Remove it with PRIVILEGED=0 if startup
# succeeds without it.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/Inkling-NVFP4}"
# Use the same image as other models for equivalent comparisons and scipy.
IMAGE="${IMAGE:-public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
SPEC_DECODING="${SPEC_DECODING:-0}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"  # vLLM 0.26.0 allows one Inkling MTP draft.
BENCH_MODE="${BENCH_MODE:-0}"
PRIVILEGED="${PRIVILEGED:-1}"
# Install packages absent from the image before startup. Nightly requires
# EXTRA_PIP="scipy" because its missing scipy kills the vision tower.
EXTRA_PIP="${EXTRA_PIP:-}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-inkling}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

extra_args=''
[ "$BENCH_MODE" = "1" ] && extra_args="$extra_args --no-enable-prefix-caching"
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args="$extra_args --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}'"
fi

docker_args=(--rm --gpus all --ipc=host)
[ "$PRIVILEGED" = "1" ] && docker_args+=(--privileged)

exec docker run "${docker_args[@]}" \
  -p "${PORT}:8000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
  --entrypoint bash \
  "${IMAGE}" \
  -c "
    set -euo pipefail
    ${EXTRA_PIP:+uv pip install --system ${EXTRA_PIP}}
    exec vllm serve /model \
      --served-model-name inkling-nvfp4 \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --tokenizer-mode inkling \
      --kernel-config.enable_flashinfer_autotune=False \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --tool-call-parser inkling \
      --enable-auto-tool-choice \
      --reasoning-parser inkling \
      ${extra_args}
  "
