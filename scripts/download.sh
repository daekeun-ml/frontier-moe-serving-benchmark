#!/usr/bin/env bash
# Download a frontier MoE checkpoint. Defaults to GLM-5.2-FP8 (703.7 GiB of safetensors).
#
# Usage:
#   bash scripts/download.sh                                  # GLM-5.2-FP8
#   MODEL_ID=deepseek-ai/DeepSeek-V4-Pro bash scripts/download.sh
#
# Why HF_XET_HIGH_PERFORMANCE=1: default settings make the client, not the
# network, the bottleneck for 700 GiB-class checkpoints. huggingface_hub 1.x
# uses Xet for transport; the old HF_HUB_ENABLE_HF_TRANSFER is deprecated and
# ignored. This flag raises Xet's parallel-transfer limit. Measured throughput
# was about 2.5 GB/s, downloading 703 GiB in roughly five minutes.
#
# Why store data under /opt/dlami/nvme: a 700 GiB checkpoint leaves little room
# on the 1.9 TiB root volume, while the 27 TiB ephemeral NVMe also offers much
# higher read bandwidth. The data disappears when the instance stops or
# terminates because the storage is ephemeral.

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

if command -v hf >/dev/null; then
  cli=(hf)
else
  cli=(uvx --from huggingface_hub hf)
fi
revision_args=()
if [[ -n "${REVISION:-}" ]]; then
  revision_args+=(--revision "$REVISION")
fi
exec "${cli[@]}" download "$MODEL_ID" "${revision_args[@]}" \
  --local-dir "$LOCAL_DIR" \
  --max-workers "$WORKERS"
