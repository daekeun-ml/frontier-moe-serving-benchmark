#!/usr/bin/env bash
# K-EXAONE 2.0 750B-A37B (NVFP4) 서빙 (8×B200). Docker.
#
# 플래그 근거는 ../uv/serve.sh 주석을 보세요(변형 선택 이유, README와 다르게 한 것,
# 포크가 불필요한 이유가 모두 거기 있습니다). 여기서는 컨테이너 특유의 부분만 설명합니다.
#
# ⚠️ 이 모델만 nightly 이미지를 씁니다. 다른 6개는 AWS DLC 0.26.0입니다.
#    이유: K-EXAONE config의 architectures가 "ExaoneMoeForCausalLM"(소문자 e)인데
#    vLLM 0.26.0 stable은 대문자 E로 등록해서 모델 해석에 실패합니다.
#    upstream main에는 소문자 등록이 병합되었으므로 nightly면 됩니다
#    (모델 README가 안내하는 git+ 포크 설치는 불필요합니다).
#
#    확인 방법:
#      docker run --rm --entrypoint python3 <IMAGE> -c "
#        from vllm.model_executor.models import registry as R
#        print('ExaoneMoeForCausalLM' in R._VLLM_MODELS)"
#
# nightly 이미지에는 scipy가 없지만 이 모델은 텍스트 전용이라 필요하지 않습니다
# (Inkling은 vision tower 때문에 필요했습니다). 그래도 EXTRA_PIP로 넣을 수 있게
# 열어두었습니다.
#
# --moe-backend: auto가 고르는 flashinfer_trtllm이 이 모델에서 깨집니다(실측).
#   ValueError: gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported
#   for Fp8QuantizationType.MxFp8 in FP8 block scale MoE.
#   블록 스케일 FP8이므로 deep_gemm을 씁니다. 이미지에 deep_gemm이 없으면
#   WITH_DEEPGEMM=1로 빌드하세요(기본은 1).
#
# --ipc=host: vLLM 워커가 공유 메모리로 통신합니다.

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/opt/dlami/nvme/models/K-EXAONE-2.0-750B-A37B-NVFP4}"
IMAGE="${IMAGE:-vllm/vllm-openai:nightly}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TP="${TP:-8}"
GPU_UTIL="${GPU_UTIL:-0.9}"
# ⚠️ README는 4를 쓰지만 이 체크포인트는 MTP layer가 1개뿐입니다
# (config의 num_nextn_predict_layers=1, 텐서도 mtp.layers.0 하나).
# 이 변형은 acceptance rate가 38.9~51.8%로 MTP가 동작하지만(FP8 변형은 0.0%)
# throughput 이득은 S5에서만 났습니다. layer 수와 맞춘 1을 기본값으로 씁니다.
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"
MOE_BACKEND="${MOE_BACKEND:-auto}"
SPEC_DECODING="${SPEC_DECODING:-0}"
BENCH_MODE="${BENCH_MODE:-0}"
WITH_DEEPGEMM="${WITH_DEEPGEMM:-1}"
EXTRA_PIP="${EXTRA_PIP:-}"

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/frontier-moe-lab/docker-kexaone-nvfp4}"
mkdir -p "$CACHE_DIR/vllm" "$CACHE_DIR/flashinfer"

# DeepGEMM 빌드에 필요한 우회 3가지는 다른 모델의 docker/serve.sh와 동일합니다
# (수학 라이브러리 헤더 보충, libnvrtc.so, VLLM_DOCKER_BUILD_CONTEXT).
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

# NVFP4는 vLLM 패치 없이 로드에 실패합니다.
#   RuntimeError: The size of tensor a (3072) must match the size of tensor b (6144)
# exaone_moe.py가 ParallelLMHead에 prefix를 넘기지 않아 exclude_modules의 lm_head가
# 무시되고 양자화됩니다. 자세한 내용은 troubleshooting/uv-native-setup-b200.md 12번.
# 컨테이너 내부 vLLM에는 호스트 패치가 적용되지 않으므로 여기서 다시 넣습니다.
lm_head_patch='
    F=$(python3 -c "import vllm.model_executor.models.exaone_moe as m; print(m.__file__)")
    if ! grep -q "prefix=maybe_prefix(prefix, \"lm_head\")" "$F"; then
      python3 - "$F" <<PATCH
import sys, pathlib
p = pathlib.Path(sys.argv[1])
t = p.read_text()
old = """                else lora_config.lora_vocab_padding_size,
                quant_config=quant_config,
            )"""
new = """                else lora_config.lora_vocab_padding_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )"""
if t.count(old) != 1:
    sys.exit(f"lm_head 패치 지점을 찾지 못했습니다(발견 {t.count(old)}개)")
p.write_text(t.replace(old, new))
print("lm_head 패치 적용:", p)
PATCH
    fi
'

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
    ${lm_head_patch}
    ${deepgemm_setup}
    export CUDA_HOME=\${CUDA_HOME:-/usr/local/cuda}
    exec vllm serve /model \
      --served-model-name k-exaone-2.0-nvfp4 \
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
