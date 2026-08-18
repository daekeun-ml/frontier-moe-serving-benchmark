#!/usr/bin/env bash
# Build the nemotron-3-ultra uv serving environment through the shared script.
#
# Version pins (vLLM 0.26.0, flashinfer-jit-cache 0.6.14, and the CUDA runtime
# override) live in this directory's pyproject.toml. The five model-independent
# workarounds live in scripts/setup-uv-env.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../../../scripts/setup-uv-env.sh" "$SCRIPT_DIR"
