#!/usr/bin/env bash
# frontier MoE 체크포인트 다운로드 (모델 공통). 기본값은 GLM-5.2-FP8 (703.7 GiB safetensors).
#
# 사용법:
#   bash scripts/download.sh                                  # GLM-5.2-FP8
#   MODEL_ID=deepseek-ai/DeepSeek-V4-Pro bash scripts/download.sh
#
# HF_XET_HIGH_PERFORMANCE=1을 켜는 이유: 700 GiB급 체크포인트를 기본 설정으로 받으면
# 네트워크가 아니라 클라이언트가 병목입니다. huggingface_hub 1.x는 전송 계층이 Xet으로
# 바뀌었고(구 HF_HUB_ENABLE_HF_TRANSFER는 deprecated, 무시됨), 이 플래그가 Xet의
# 병렬 전송 상한을 올립니다. 실측 약 2.5 GB/s로 703 GiB를 5분대에 받았습니다.
#
# 저장 위치를 /opt/dlami/nvme로 두는 이유: 루트 볼륨(1.9 TiB)에 700 GiB를 넣으면
# 여유가 빠듯하고, ephemeral NVMe(27 TiB)가 읽기 대역폭도 훨씬 높습니다.
# 단 ephemeral이라 인스턴스 stop/terminate 시 사라집니다.

set -euo pipefail

MODEL_ID="${MODEL_ID:-zai-org/GLM-5.2-FP8}"
MODELS_ROOT="${MODELS_ROOT:-/opt/dlami/nvme/models}"
LOCAL_DIR="${LOCAL_DIR:-${MODELS_ROOT}/${MODEL_ID##*/}}"
WORKERS="${WORKERS:-16}"

mkdir -p "$LOCAL_DIR"

echo "model     : $MODEL_ID"
echo "local dir : $LOCAL_DIR"
echo "workers   : $WORKERS"

export HF_XET_HIGH_PERFORMANCE=1

exec uvx --from "huggingface_hub[hf_xet]" hf download "$MODEL_ID" \
  --local-dir "$LOCAL_DIR" \
  --max-workers "$WORKERS"
