#!/usr/bin/env bash
# Build the k-exaone-2.0-nvfp4 uv serving environment through the shared script.
#
# Unlike other models, this uses the nightly-specific setup script. K-EXAONE
# 2.0 has an architecture-name mismatch that prevents resolution on vLLM
# 0.26.0 stable. See the comments in this directory's pyproject.toml.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/../../../scripts/setup-uv-env-nightly.sh" "$SCRIPT_DIR"
