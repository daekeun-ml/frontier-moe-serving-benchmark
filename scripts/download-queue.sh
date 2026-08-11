#!/usr/bin/env bash
# 여러 체크포인트를 순차 다운로드합니다.
#
# 순차로 도는 이유: 동시에 받으면 대역폭과 NVMe 쓰기를 나눠 쓰게 되고, 실측
# 약 2.5 GB/s는 이미 단일 다운로드로 회선을 채우는 값이라 병렬화 이득이 없습니다.
# 그리고 하나가 끝난 직후 그 모델을 검증할 수 있어 전체 대기 시간이 줄어듭니다.
#
# 사용법:
#   bash scripts/download-queue.sh XiaomiMiMo/MiMo-V2.5-Pro inclusionAI/Ring-2.6-1T
#
# 진행 상황은 MODELS_ROOT의 각 디렉터리 크기로 확인하세요.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$#" -eq 0 ]; then
  echo "사용법: bash scripts/download-queue.sh <model-id> [<model-id> ...]" >&2
  exit 1
fi

for model_id in "$@"; do
  echo "==================================================="
  echo " $model_id"
  echo "==================================================="
  # set -e를 쓰지 않는 이유: 한 모델이 실패해도 나머지는 계속 받게 합니다
  # (밤새 돌려두는 용도라 하나 때문에 전체가 멈추면 손해가 큽니다).
  if MODEL_ID="$model_id" bash "$REPO_ROOT/scripts/download.sh"; then
    echo "OK: $model_id"
  else
    echo "FAILED: $model_id (다음 모델로 계속합니다)" >&2
  fi
  echo
done

echo "큐 완료."
