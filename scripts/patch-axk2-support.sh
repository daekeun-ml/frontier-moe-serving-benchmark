#!/usr/bin/env bash
# Backport A.X K2 (axk2) model support into an installed vLLM 0.26.0.
#
# Why: skt/A.X-K2 needs Sparse Gated Attention (a top-k indexer over MLA) and
# Gated Norm, neither of which upstream vLLM implements. Upstream registers
# only AXK1ForCausalLM, whose MLA path hardcodes indexer=None, is_sparse=False,
# so the checkpoint cannot load at all (unknown architecture AXK2ForCausalLM)
# and would produce wrong output even if forced onto AXK1.
#
# The model card points at SKT-AI/vllm branch axk2-v0.23.0, which is upstream
# v0.23.0 plus this support. We backport onto 0.26.0 instead so A.X-K2 is
# measured on the same engine as the other checkpoints in this repo -- a
# v0.23.0 fork would put the numbers three vLLM releases away from everything
# else and make the comparison meaningless.
#
# Backporting is viable because the SKT change adds two files and touches
# existing ones only to register names: 6 modified lines, 0 deletions. Every
# vLLM internal symbol axk2.py imports exists in 0.26.0 (verified: 0 missing).
# The DeepSeek-V3.2 sparse-attention infrastructure it builds on
# (SparseAttnIndexer, mla.indexer, MLAAttentionSpec) is already there.
#
# Usage:
#   bash scripts/patch-axk2-support.sh models/ax-k2-fp8/uv
#
# Idempotent: re-running on a patched venv reports "already patched" and exits 0.

set -euo pipefail

UV_DIR="${1:?usage: patch-axk2-support.sh <model-uv-dir>}"
UV_DIR="$(cd "$UV_DIR" && pwd)"
VENV_PY="${VENV_PY:-$UV_DIR/.venv/bin/python}"
SRC_REF="${SRC_REF:-axk2-v0.23.0}"
SRC_REPO="${SRC_REPO:-https://raw.githubusercontent.com/SKT-AI/vllm}"

[ -x "$VENV_PY" ] || { echo "venv python이 없습니다: $VENV_PY" >&2; exit 1; }

SITE="$("$VENV_PY" -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')"
VER="$("$VENV_PY" -c 'import vllm;print(vllm.__version__)')"
echo "vllm $VER  ($SITE)"

# The upstream FusedMoE symbol moved in 0.26.1 nightly, so axk2.py's imports
# resolve on 0.26.0 but not on nightly. Refuse rather than half-apply.
case "$VER" in
  0.26.0) ;;
  *) echo "이 패치는 vLLM 0.26.0 기준입니다 (현재 $VER)." >&2
     echo "nightly에서는 FusedMoE import가 맞지 않습니다. 계속하려면 FORCE=1." >&2
     [ "${FORCE:-0}" = "1" ] || exit 1 ;;
esac

# Ask vLLM itself rather than grepping files: a partially applied patch (files
# copied but a registration edit skipped) must not report success. That happened
# once because the fork spells the MLA model_type "AXK1" while 0.26.0 spells it
# "axk1", so the anchor did not match and one edit was silently skipped.
if "$VENV_PY" - <<'PY' >/dev/null 2>&1
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.configs import AXK2Config  # noqa: F401
from vllm.config import ModelConfig  # noqa: F401
import vllm.transformers_utils.model_arch_config_convertor as c
assert "AXK2ForCausalLM" in ModelRegistry.get_supported_archs()
assert "axk2" in open(c.__file__).read()
PY
then
  echo "이미 패치되어 있습니다."
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fsSL "$SRC_REPO/$SRC_REF/vllm/model_executor/models/axk2.py" -o "$TMP/model.py"
curl -fsSL "$SRC_REPO/$SRC_REF/vllm/transformers_utils/configs/axk2.py" -o "$TMP/config.py"

# Check content before touching the venv: a 404 or an HTML error page would
# otherwise land in site-packages as a .py file and only fail at import time.
grep -q 'class AXK2ForCausalLM' "$TMP/model.py" || { echo "axk2.py 내용이 예상과 다릅니다" >&2; exit 1; }
grep -q 'class AXK2Config' "$TMP/config.py" || { echo "configs/axk2.py 내용이 예상과 다릅니다" >&2; exit 1; }

cp "$TMP/model.py" "$SITE/model_executor/models/axk2.py"
cp "$TMP/config.py" "$SITE/transformers_utils/configs/axk2.py"
echo "  복사: axk2.py ($(wc -l <"$TMP/model.py")줄), configs/axk2.py ($(wc -l <"$TMP/config.py")줄)"

# Four registration edits. Each mirrors the AXK1 entry that sits next to it,
# so an upstream rename of those anchors makes this fail loudly instead of
# silently skipping a hook.
"$VENV_PY" - "$SITE" <<'PY'
import sys, pathlib

site = pathlib.Path(sys.argv[1])
edits = [
    ("model_executor/models/registry.py",
     '    "AXK1ForCausalLM": ("AXK1", "AXK1ForCausalLM"),\n',
     '    "AXK2ForCausalLM": ("axk2", "AXK2ForCausalLM"),\n'),
    ("transformers_utils/config.py",
     "    afmoe=\"AfmoeConfig\",\n",
     "    axk2=\"AXK2Config\",\n"),
    ("transformers_utils/configs/__init__.py",
     '    "AXK1Config": "vllm.transformers_utils.configs.AXK1",\n',
     '    "AXK2Config": "vllm.transformers_utils.configs.axk2",\n'),
    ("transformers_utils/configs/__init__.py",
     '    "AXK1Config",\n',
     '    "AXK2Config",\n'),
]

for rel, anchor, add in edits:
    p = site / rel
    src = p.read_text()
    if add in src:
        print(f"  건너뜀 (이미 있음): {rel}")
        continue
    if anchor not in src:
        raise SystemExit(f"기준 줄을 찾지 못했습니다: {rel}\n  찾던 것: {anchor!r}")
    p.write_text(src.replace(anchor, anchor + add, 1))
    print(f"  패치: {rel}")

# is_deepseek_mla() gates the MLA code path. axk2 is MLA-based, so every
# model_type tuple listing axk1 needs axk2 too, or the model silently falls
# back to plain attention.
#
# The A.X K1 model_type is spelled "axk1" in 0.26.0 but "AXK1" on the fork's
# v0.23.0 base. Match either, and anchor on the line so indentation is
# preserved wherever the tuple appears (two call sites in 0.26.0).
import re

p = site / "transformers_utils/model_arch_config_convertor.py"
src = p.read_text()
if '"axk2"' in src:
    print("  건너뜀 (이미 있음): model_arch_config_convertor.py")
else:
    new, n = re.subn(
        r'^(\s*)"(axk1|AXK1)",$',
        lambda m: f'{m.group(1)}"{m.group(2)}",\n{m.group(1)}"axk2",',
        src,
        flags=re.MULTILINE,
    )
    if n == 0:
        raise SystemExit("model_arch_config_convertor.py에서 axk1 항목을 찾지 못했습니다")
    p.write_text(new)
    print(f"  패치: model_arch_config_convertor.py ({n}곳)")
PY

echo "검증 중..."
"$VENV_PY" - <<'PY'
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.configs import AXK2Config
from vllm.transformers_utils.config import _CONFIG_REGISTRY
import vllm.transformers_utils.model_arch_config_convertor as conv

assert "AXK2ForCausalLM" in ModelRegistry.get_supported_archs(), "arch 등록 실패"
assert AXK2Config.model_type == "axk2", "model_type 불일치"
assert "axk2" in _CONFIG_REGISTRY, "config 레지스트리 등록 실패"
# Verify that axk2 participates in MLA path selection; otherwise it silently
# falls back to standard attention.
assert conv.__file__ and '"axk2"' in open(conv.__file__).read(), "is_deepseek_mla 미등록"
# Import the model module so missing vLLM 0.26.0 internals required by axk2.py
# surface here as ImportError.
import importlib

mod = importlib.import_module("vllm.model_executor.models.axk2")
assert hasattr(mod, "AXK2ForCausalLM"), "AXK2ForCausalLM 클래스가 없습니다"
print("  등록/config/MLA 판정/모듈 import 4가지 모두 통과")
PY

echo "완료."
