#!/usr/bin/env bash
# nemotron-3-ultra uv 서빙 환경 구성. 실제 작업은 공통 스크립트가 합니다.
#
# 버전 pin(vllm 0.26.0, flashinfer-jit-cache 0.6.14, CUDA runtime override)은
# 이 디렉터리의 pyproject.toml에 있고, 우회 5가지는 모델 무관이라
# scripts/setup-uv-env.sh에 있습니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../../../scripts/setup-uv-env.sh" "$SCRIPT_DIR"
