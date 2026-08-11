#!/usr/bin/env bash
# ax-k2-fp8 uv 서빙 환경 구성. 공통 스크립트가 환경을 만들고, 그 뒤에
# A.X K2 모델 지원을 vLLM 0.26.0에 이식합니다.
#
# 버전 pin(vllm 0.26.0, flashinfer-jit-cache 0.6.14, CUDA runtime override)은
# 이 디렉터리의 pyproject.toml에 있고, 우회 5가지는 모델 무관이라
# scripts/setup-uv-env.sh에 있습니다.
#
# 이식이 필요한 이유: upstream vLLM에는 AXK2ForCausalLM이 없습니다(AXK1만 있고
# 그 MLA 경로는 indexer=None으로 고정되어 A.X K2의 Sparse Gated Attention을
# 표현하지 못합니다). 근거와 이식 범위는 patch 스크립트 주석에 있습니다.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR/../../.."

bash "$REPO_ROOT/scripts/setup-uv-env.sh" "$SCRIPT_DIR"

# uv sync가 vllm을 재설치하면 이식분이 사라지므로 마지막에 다시 적용합니다.
# (같은 이유로 serve.sh도 기동 전에 패치 상태를 확인합니다.)
exec bash "$REPO_ROOT/scripts/patch-axk2-support.sh" "$SCRIPT_DIR"
