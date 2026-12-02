#!/usr/bin/env bash
# Install the vendor A.X K2 native sparse/gated implementation in vLLM.
#
# Why: skt/A.X-K2 needs Sparse Gated Attention (a top-k indexer over MLA) and
# Gated Norm. The vLLM 0.34 registry has no native AXK2ForCausalLM and its
# generic Transformers attention adapter does not forward the sparse indices.
#
# The model card points at SKT-AI/vllm branch axk2-v0.23.0, which is upstream
# v0.23.0 plus this support. The historical 0.26 runtime needs registration
# only. The current 0.34 runtime also needs its MoE factory and sparse MLA
# index-ready event in the vendor model's forward path.
#
# Usage:
#   bash scripts/patch-axk2-support.sh models/ax-k2-fp8/uv
#   bash scripts/patch-axk2-support.sh --installed   # current vLLM 0.34.0 container
#
# Idempotent: re-running on a patched venv reports "already patched" and exits 0.

set -euo pipefail

UV_DIR="${1:?usage: patch-axk2-support.sh <model-uv-dir> or --installed}"
if [[ "$UV_DIR" == "--installed" ]]; then
  VENV_PY="${VENV_PY:-$(command -v python3)}"
else
  UV_DIR="$(cd "$UV_DIR" && pwd)"
  VENV_PY="${VENV_PY:-$UV_DIR/.venv/bin/python}"
fi
SRC_REPO="${SRC_REPO:-https://raw.githubusercontent.com/SKT-AI/vllm}"

[ -x "$VENV_PY" ] || { echo "venv python이 없습니다: $VENV_PY" >&2; exit 1; }

SITE="$("$VENV_PY" -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')"
VER="$("$VENV_PY" -c 'import vllm;print(vllm.__version__)')"
echo "vllm $VER  ($SITE)"

case "$VER" in
  0.34.0) SRC_REF="${SRC_REF:-2146b39e34e1438b1e0b5e5f4aa4163fe95d909a}" ;;
  0.26.0) ;;
  *) echo "지원하는 vLLM 버전: 0.26.0, 0.34.0 (현재 $VER)." >&2
     echo "nightly에서는 FusedMoE import가 맞지 않습니다. 계속하려면 FORCE=1." >&2
     [ "${FORCE:-0}" = "1" ] || exit 1 ;;
esac
SRC_REF="${SRC_REF:-axk2-v0.23.0}"

# Ask vLLM itself rather than grepping files: a partially applied patch (files
# copied but a registration edit skipped) must not report success. That happened
# once because the fork spells the MLA model_type "AXK1" while 0.26.0 spells it
# "axk1", so the anchor did not match and one edit was silently skipped.
if "$VENV_PY" - <<'PY' >/dev/null 2>&1
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.configs import AXK2Config  # noqa: F401
from vllm.model_executor.models import axk2
from vllm import __version__
from vllm.config import ModelConfig  # noqa: F401
import vllm.transformers_utils.model_arch_config_convertor as c
assert "AXK2ForCausalLM" in ModelRegistry.get_supported_archs()
assert hasattr(axk2, "AXK2ForCausalLM")
if __version__ == "0.34.0":
    assert "self.mla_attn.impl.record_logical_topk_ready()" in open(axk2.__file__).read()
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

if [[ "$VER" == "0.34.0" ]]; then
  printf '%s  %s\n' \
    2cf42d9f108bbfa5ae7fdb606e98fa7d99157c15fb273fa41205ef1d80ab9843 "$TMP/model.py" \
    13383a63ac0983b89adb477f00e3e4082bda326a53fa16ace977bd35af54d4e4 "$TMP/config.py" \
    | sha256sum --check
  "$VENV_PY" - "$TMP/model.py" <<'PY'
from pathlib import Path
import ast
import sys

path = Path(sys.argv[1])
source = path.read_text().replace("    FusedMoE,\n", "    FusedMoEFactory as FusedMoE,\n")
# The 0.34 factory owns the router when constructed with gate=self.gate.
# Use the same call as 0.34's native DeepseekV2MoE.forward.
start = source.index("        if self.experts.is_internal_router:")
end = source.index("        if self.is_sequence_parallel:", start)
source = source[:start] + """        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=hidden_states
        )

""" + source[end:]
# Tell the sparse MLA side stream when this layer's indexer has produced its
# logical top-k indices. This matches MultiHeadLatentAttentionWrapper.forward.
indexer = """        if self.indexer and self.is_sparse:
            _topk_indices = self.indexer(
                hidden_states, q_c, positions, self.indexer_rope_emb
            )
"""
if source.count(indexer) != 1:
    raise SystemExit("Expected exactly one vendor sparse indexer call")
source = source.replace(indexer, indexer + """        if self.is_sparse:
            self.mla_attn.impl.record_logical_topk_ready()
""")
ast.parse(source)
path.write_text(source)
PY
fi

cp "$TMP/model.py" "$SITE/model_executor/models/axk2.py"
cp "$TMP/config.py" "$SITE/transformers_utils/configs/axk2.py"
echo "  복사: axk2.py ($(wc -l <"$TMP/model.py")줄), configs/axk2.py ($(wc -l <"$TMP/config.py")줄)"

# Four registration edits. Each mirrors the AXK1 entry that sits next to it,
# so an upstream rename of those anchors makes this fail loudly instead of
# silently skipping a hook.
"$VENV_PY" - "$SITE" "$VER" <<'PY'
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
if sys.argv[2] == "0.34.0":
    edits[1:] = [
        ("transformers_utils/config.py",
         "_CONFIG_REGISTRY: dict[str, type[PreTrainedConfig]] = LazyConfigDict(\n",
         '    axk2="AXK2Config",\n'),
        ("transformers_utils/configs/__init__.py",
         "_CLASS_TO_MODULE: dict[str, str] = {\n",
         '    "AXK2Config": "vllm.transformers_utils.configs.axk2",\n'),
        ("transformers_utils/configs/__init__.py", "__all__ = [\n", '    "AXK2Config",\n'),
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
