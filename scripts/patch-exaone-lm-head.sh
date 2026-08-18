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
#   `uv sync` removes the patch, so rerun it after every setup.

set -euo pipefail

UV_DIR="${1:?사용법: bash scripts/patch-exaone-lm-head.sh <model-uv-dir>}"
TARGET="$UV_DIR/.venv/lib/python3.12/site-packages/vllm/model_executor/models/exaone_moe.py"

if [ ! -f "$TARGET" ]; then
  echo "exaone_moe.py를 찾을 수 없습니다: $TARGET" >&2
  exit 1
fi

if grep -q 'prefix=maybe_prefix(prefix, "lm_head")' "$TARGET"; then
  echo "이미 패치되어 있습니다: $TARGET"
  exit 0
fi

python3 - "$TARGET" <<'PY'
import sys, pathlib

p = pathlib.Path(sys.argv[1])
text = p.read_text()
old = """                else lora_config.lora_vocab_padding_size,
                quant_config=quant_config,
            )"""
new = """                else lora_config.lora_vocab_padding_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )"""

if text.count(old) != 1:
    sys.exit(
        f"패치 지점을 찾지 못했습니다(발견 {text.count(old)}개). "
        "vLLM 버전이 바뀌어 코드가 달라졌을 수 있습니다. 수동으로 확인하세요."
    )
if "maybe_prefix" not in text:
    sys.exit("maybe_prefix가 import되어 있지 않습니다. 수동으로 확인하세요.")

p.write_text(text.replace(old, new))
print(f"패치 적용: {p}")
PY
