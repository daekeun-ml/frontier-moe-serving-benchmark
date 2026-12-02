#!/usr/bin/env bash
# Add the lm_head prefix in vLLM's exaone_moe.py to work around an NVFP4 load bug.
#
# Symptom (NVFP4 only):
#   RuntimeError: The size of tensor a (3072) must match the size of tensor b (6144)
#     at non-singleton dimension 1
#   FAILED param prefix='lm_head.weight' param.shape=(19200, 3072)
#
# Cause: exaone_moe.py does not pass a prefix when constructing ParallelLMHead.
#   With the default prefix "", ModelOpt.is_layer_excluded("") returns False.
#   This ignores lm_head in hf_quant_config.json's exclude_modules and
#   quantizes lm_head to NVFP4. hidden_size 6144 is then packed to 3072, which
#   does not match the BF16 checkpoint shape of 153600 x 6144.
#
#   In vLLM 0.26.1rc1.dev523, 127 of 133 models using ParallelLMHead pass the
#   prefix; exaone_moe.py is an exception. The FP8 variant does not quantize
#   lm_head, so the bug is not exposed there.
#
# Usage: bash scripts/patch-exaone-lm-head.sh <model-uv-dir>
#        bash scripts/patch-exaone-lm-head.sh --installed   # current vLLM container
#   `uv sync` removes the patch, so rerun it after every setup.

set -euo pipefail

UV_DIR="${1:?사용법: bash scripts/patch-exaone-lm-head.sh <model-uv-dir> 또는 --installed}"
if [[ "$UV_DIR" == "--installed" ]]; then
  TARGET="$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).parent / "model_executor/models/exaone_moe.py")')"
else
  TARGET="$UV_DIR/.venv/lib/python3.12/site-packages/vllm/model_executor/models/exaone_moe.py"
fi

if [ ! -f "$TARGET" ]; then
  echo "exaone_moe.py를 찾을 수 없습니다: $TARGET" >&2
  exit 1
fi

python3 - "$TARGET" <<'PY'
import ast
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text()
tree = ast.parse(source)
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
         and isinstance(n.func, ast.Name) and n.func.id == "ParallelLMHead"]
if len(calls) != 1:
    sys.exit(f"ParallelLMHead 호출이 {len(calls)}개입니다: {path}")
call = calls[0]
if any(arg.arg == "prefix" for arg in call.keywords):
    print(f"ParallelLMHead prefix가 이미 설정되어 있습니다: {path}")
    sys.exit(0)

quant = next((arg for arg in call.keywords if arg.arg == "quant_config"), None)
lines = source.splitlines(keepends=True)
closing = call.end_lineno - 1
if quant is None or lines[closing].strip() != ")" or "maybe_prefix" not in source:
    sys.exit(f"지원하지 않는 ParallelLMHead 호출 형식입니다: {path}")
lines.insert(closing, " " * quant.col_offset + 'prefix=maybe_prefix(prefix, "lm_head"),\n')
updated = "".join(lines)
ast.parse(updated)
path.write_text(updated)
print(f"패치 적용: {path}")
PY
