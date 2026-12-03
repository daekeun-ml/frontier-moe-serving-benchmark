#!/usr/bin/env bash
# The NVIDIA Inkling MTP loader inherits ModelOpt from its NVFP4 target.
# The released checkpoint stores every MTP depth in BF16.
set -euo pipefail

python3 - "${2:?expected --installed CHECKPOINT}" <<'PY'
import json
import sys
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

from safetensors import safe_open

checkpoint = Path(sys.argv[1])
index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
by_shard = defaultdict(list)
for name, shard in index["weight_map"].items():
    if ".mtp." in name:
        by_shard[shard].append(name)
if not by_shard:
    sys.exit("Missing Inkling MTP weights")
for shard, names in by_shard.items():
    with safe_open(checkpoint / shard, framework="pt", device="cpu") as weights:
        if any(weights.get_slice(name).get_dtype() != "BF16" for name in names):
            sys.exit("This Inkling draft is not entirely BF16")

path = Path(find_spec("vllm").origin).parent / "models/inkling/nvidia/mtp.py"
source = path.read_text()
before = "idx in local_ids,\n                    quant_config=vllm_config.quant_config,"
after = "idx in local_ids,\n                    quant_config=None,"
if before not in source and source.count(after) == 1:
    sys.exit(0)
if source.count(before) != 1:
    sys.exit(f"Unexpected Inkling MTP depth constructor in {path}")
path.write_text(source.replace(before, after))
PY
