#!/usr/bin/env bash
# k-exaone-2.0-nvfp4 uv 서빙 환경 구성. 실제 작업은 공통 스크립트가 합니다.
#
# ⚠️ 다른 모델과 달리 nightly 전용 스크립트를 씁니다. K-EXAONE 2.0은
# vLLM 0.26.0 stable에서 아키텍처 이름이 어긋나 해석에 실패합니다
# (자세한 이유는 이 디렉터리의 pyproject.toml 주석 참고).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../../../scripts/setup-uv-env-nightly.sh" "$SCRIPT_DIR"
