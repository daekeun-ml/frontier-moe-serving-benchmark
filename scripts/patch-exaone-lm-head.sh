#!/usr/bin/env bash
# vLLM의 exaone_moe.py에 lm_head prefix를 넣습니다. K-EXAONE NVFP4 로딩 버그 우회.
#
# 증상 (NVFP4에서만 발생):
#   RuntimeError: The size of tensor a (3072) must match the size of tensor b (6144)
#     at non-singleton dimension 1
#   FAILED param prefix='lm_head.weight' param.shape=(19200, 3072)
#
# 원인: exaone_moe.py가 ParallelLMHead를 만들 때 prefix를 넘기지 않습니다.
#   prefix가 기본값 ""이면 ModelOpt의 is_layer_excluded("")가 False가 되어
#   hf_quant_config.json의 exclude_modules에 lm_head가 있어도 무시되고,
#   lm_head가 NVFP4로 양자화됩니다. 그러면 hidden_size 6144가 packing factor 2로
#   3072가 되어 BF16 체크포인트(153600 x 6144)와 shape이 어긋납니다.
#
#   vLLM 0.26.1rc1.dev523 기준으로 ParallelLMHead를 쓰는 모델 133개 중 127개는
#   prefix를 넘기고 exaone_moe.py가 그 예외입니다. FP8 변형은 lm_head를 양자화하지
#   않으므로 이 버그가 드러나지 않습니다.
#
# 사용법: bash scripts/patch-exaone-lm-head.sh <model-uv-dir>
#   uv sync를 다시 돌리면 패치가 사라지므로 setup 후 매번 실행해야 합니다.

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
