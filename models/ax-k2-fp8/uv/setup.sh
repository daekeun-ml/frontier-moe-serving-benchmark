#!/usr/bin/env bash
# Build the ax-k2-fp8 uv serving environment. The shared script creates the
# environment, then A.X K2 model support is backported into vLLM 0.26.0.
#
# Version pins (vLLM 0.26.0, flashinfer-jit-cache 0.6.14, and the CUDA runtime
# override) live in this directory's pyproject.toml. The five model-independent
# workarounds live in scripts/setup-uv-env.sh.
#
# The backport is required because upstream vLLM lacks AXK2ForCausalLM. AXK1 is
# present, but its MLA path hardcodes indexer=None and cannot represent A.X K2's
# Sparse Gated Attention. See the patch script comments for evidence and scope.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR/../../.."

bash "$REPO_ROOT/scripts/setup-uv-env.sh" "$SCRIPT_DIR"

# Apply the backport last because uv sync reinstalls vLLM and removes it.
# serve.sh checks patch status before startup for the same reason.
exec bash "$REPO_ROOT/scripts/patch-axk2-support.sh" "$SCRIPT_DIR"
