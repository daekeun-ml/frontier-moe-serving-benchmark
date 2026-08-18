#!/usr/bin/env bash
# Download multiple checkpoints sequentially.
#
# Sequential downloads avoid splitting network bandwidth and NVMe writes. A
# single measured download already saturates the connection at about 2.5 GB/s,
# so parallel downloads offer no benefit. Each model can also be validated as
# soon as it finishes, reducing total wait time.
#
# Usage:
#   bash scripts/download-queue.sh XiaomiMiMo/MiMo-V2.5-Pro inclusionAI/Ring-2.6-1T
#
# Monitor progress through the size of each directory under MODELS_ROOT.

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
  # Do not use set -e: continue downloading the remaining models after one
  # fails. This script is intended for unattended overnight runs.
  if MODEL_ID="$model_id" bash "$REPO_ROOT/scripts/download.sh"; then
    echo "OK: $model_id"
  else
    echo "FAILED: $model_id (다음 모델로 계속합니다)" >&2
  fi
  echo
done

echo "큐 완료."
