#!/usr/bin/env bash
# Serve K-EXAONE 2.0 750B-A37B FP8 on 8xB200 with Docker.
#
# See ../uv/serve.sh for variant selection, README differences, and why forks
# are unnecessary. This file documents only container-specific behavior.
#
# This model alone uses the nightly image; the other six use AWS DLC 0.26.0.
# K-EXAONE config names "ExaoneMoeForCausalLM" with lowercase e, while stable
# 0.26.0 registers uppercase E and fails model resolution. Upstream main has the
# lowercase registration, so nightly is sufficient and the model README's git+
# fork installation is unnecessary.
#
# Verification:
#      docker run --rm --entrypoint python3 <IMAGE> -c "
#        from vllm.model_executor.models import registry as R
#        print('ExaoneMoeForCausalLM' in R._VLLM_MODELS)"
#
# The nightly image lacks scipy, but this text-only model does not require it.
# Inkling needed scipy for its vision tower. EXTRA_PIP remains available.
#
# --moe-backend: auto-selected flashinfer_trtllm fails on this model.
#   ValueError: gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported
#   for Fp8QuantizationType.MxFp8 in FP8 block scale MoE.
#   Use deep_gemm for block-scaled FP8. WITH_DEEPGEMM=1 builds it when absent
#   from the image and is the default.
#
# --ipc=host: vLLM workers communicate through shared memory.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/K-EXAONE-2.0-750B-A37B-FP8}"
IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# The README uses four drafts, but this checkpoint has one MTP layer:
# num_nextn_predict_layers=1 and only mtp.layers.0. Measured acceptance remained
# 0.0% regardless of draft count, so MTP is effectively inactive. Four drafts
# lose more than one in S1 (-21.6% versus -11.3%), so the default matches the
# layer count at one. Benchmarks favor disabling MTP; see benchmark.md.
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
MOE_BACKEND="${MOE_BACKEND:-deep_gemm}"
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-1}"
EXTRA_PIP="${EXTRA_PIP:-}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-kexaone}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

# DeepGEMM uses the same three workarounds as other Docker paths: add missing
# math-library headers, link libnvrtc.so, and set VLLM_DOCKER_BUILD_CONTEXT.
deepgemm_setup=''
if [ "$WITH_DEEPGEMM" = "1" ]; then
  deepgemm_setup='
    if ! python3 -c "import deep_gemm" 2>/dev/null; then
      export CUDA_HOME=/usr/local/cuda
      export VLLM_DOCKER_BUILD_CONTEXT=1
      PIP_CU13=$(python3 -c "import nvidia,os;print(os.path.join(os.path.dirname(nvidia.__file__),\"cu13\"))" 2>/dev/null || echo "")
      if [ -n "$PIP_CU13" ] && [ -d "$PIP_CU13/include" ]; then
        for h in "$PIP_CU13"/include/*.h; do
          b=$(basename "$h")
          [ -e "/usr/local/cuda/include/$b" ] || ln -sfn "$h" "/usr/local/cuda/include/$b"
        done
      fi
      ln -sfn libnvrtc.so.13 /usr/local/cuda/lib64/libnvrtc.so 2>/dev/null || true
      curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/main/tools/install_deepgemm.sh" -o /tmp/dg.sh
      bash /tmp/dg.sh || echo "경고: DeepGEMM 빌드 실패 (FP8 성능 저하)" >&2
    fi
  '
fi

extra_args=''
[ "$BENCH_MODE" = "1" ] && extra_args="$extra_args --no-enable-prefix-caching"
if [ "$SPEC_DECODING" = "1" ]; then
  extra_args="$extra_args --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPEC_TOKENS}}'"
fi

exec docker run --rm --gpus all \
  --ipc=host \
  -p "${PORT}:8000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
  -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
  -e VLLM_DEEP_GEMM_WARMUP=skip \
  --entrypoint bash \
  "${IMAGE}" \
  -c "
    set -euo pipefail
    ${EXTRA_PIP:+uv pip install --system ${EXTRA_PIP}}
    ${deepgemm_setup}
    export CUDA_HOME=\${CUDA_HOME:-/usr/local/cuda}
    exec vllm serve /model \
      --served-model-name k-exaone-2.0-fp8 \
      --tensor-parallel-size ${TP} \
      --trust-remote-code \
      --max-model-len ${MAX_MODEL_LEN} \
      --max-num-seqs ${MAX_NUM_SEQS} \
      --gpu-memory-utilization ${GPU_UTIL} \
      --reasoning-parser qwen3 \
      --tool-call-parser qwen3_xml \
      --enable-auto-tool-choice \
      --moe-backend ${MOE_BACKEND} \
      ${extra_args} \
      --compilation-config '{\"cudagraph_mode\":\"${CUDAGRAPH_MODE}\"}'
  "
