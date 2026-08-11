"""Decide whether a checkpoint fits in HBM, before downloading it.

Two judgements with very different confidence, kept visibly separate:

  weights  A lookup, not an estimate. The HF API reports safetensors file
           sizes and those bytes are what land in HBM. Reproduces the measured
           weight size of all 9 benchmarked checkpoints to within 0.1 GiB.

  KV       Calibrated per model from vLLM's own log lines
           (Available KV cache memory / GPU KV cache size). For a checkpoint
           not in that table there is no honest single number: computing it
           from config was verified against these 9 and lands anywhere from
           0.13x to 2.5x depending on architecture, without erroring. So an
           unmeasured architecture returns a confidence grade, and the two
           families that failed outright return no number at all.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3
API = "https://huggingface.co/api/models"
CALIBRATION = Path(__file__).parent / "calibration.json"

# nvidia-smi reports 183,359 MiB per B200; vLLM sees 178.34 GiB after ECC
# reservation, which is what the KV budget is actually carved from.
GPUS = {
    "b200": 178.34,
    "b300": 268.0,
    "h200": 139.7,
    "h100": 79.2,
}
DEFAULT_GPU = "b200"
DEFAULT_COUNT = 8
DEFAULT_CTX = 131072
DEFAULT_UTIL = 0.9

# Per-GPU cost beyond weights and KV: activation peak, communication buffers,
# CUDA graphs. Measured 2.78-13.17 GiB across the 9 checkpoints, so this is a
# band rather than a constant.
OVERHEAD_MIN, OVERHEAD_MAX = 2.8, 13.2

# Architectures where computing KV from config was verified wrong by a wide
# enough margin that reporting a number would mislead. Detected by config key.
REFUSE = {
    "num_kv_heads_for_linear_attn": "linear attention이 섞여 있습니다 (Ring 검증에서 0.13배)",
    "use_sconv": "short convolution 캐시가 있습니다 (Inkling 검증에서 2.52배)",
}


@dataclass
class Weights:
    gib: float
    shards: int
    dtypes: str
    exact: bool          # True: file sizes looked up. False: derived from a param count.
    low: float = 0.0     # only meaningful when exact is False
    high: float = 0.0


@dataclass
class KV:
    bytes_per_token: float | None
    source: str          # "measured", "unverified", "refused"
    note: str = ""
    # util and per-GPU overhead as actually observed for this checkpoint. Both
    # differ per model (util 0.90-0.95, overhead 2.8-13.2 GiB), so reusing one
    # default understates KV for the models that ran at a higher util.
    util: float | None = None
    overhead_gib: float | None = None


def _api(path: str) -> dict:
    req = urllib.request.Request(f"{API}/{path}", headers={"User-Agent": "runner-estimate"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def load_calibration() -> dict:
    return json.loads(CALIBRATION.read_text())


def lookup_weights(repo: str) -> Weights:
    """Sum safetensors file sizes. Not derived from parameter counts.

    Reported parameter counts overstate 4-bit checkpoints 2x because packed
    weights are counted as U8/I8 (Kimi-K3: 2642 vs 1454 GiB).
    """
    meta = _api(f"{repo}?blobs=true")
    shards = [s for s in meta.get("siblings") or [] if s["rfilename"].endswith(".safetensors")]
    if not shards:
        raise LookupError(f"{repo}: safetensors 파일이 없습니다")
    total = sum(s.get("size") or 0 for s in shards)

    params = (_api(repo).get("safetensors") or {}).get("parameters") or {}
    top = sorted(params.items(), key=lambda x: -x[1])[:4]
    dtypes = ", ".join(f"{k} {v / 1e9:.1f}B" for k, v in top)
    return Weights(gib=total / GIB, shards=len(shards), dtypes=dtypes, exact=True)


def estimate_weights(params_b: float, precision: str, calib: dict) -> Weights:
    """Bracket the weight size from a parameter count, using measured spread.

    Precision alone does not pin this down: routed experts are quantized while
    attention and norms often stay BF16, and that ratio differs per model. The
    9 measured checkpoints give 0.54-1.04 bytes/param for the same "fp8".
    """
    band = calib["bytes_per_param"].get(precision)
    if band is None:
        known = ", ".join(calib["bytes_per_param"])
        raise LookupError(f"{precision}는 실측 근거가 없습니다. 사용 가능: {known}")
    low = params_b * 1e9 * band["min"] / GIB
    high = params_b * 1e9 * band["max"] / GIB
    return Weights(
        gib=(low + high) / 2, shards=0, exact=False, low=low, high=high,
        dtypes=f"{precision} 실측 {band['n']}개 기준 {band['min']}~{band['max']} bytes/param",
    )


def lookup_kv(repo: str, calib: dict) -> KV:
    """Measured bytes/token if we have served this checkpoint, else a grade."""
    for key, m in calib["models"].items():
        if m["repo"].lower() == repo.lower():
            return KV(
                bytes_per_token=m["bytes_per_token"],
                source="measured",
                note=f"{key}, {calib['meta']['measured_at']}, ctx {m['measured_ctx']:,}",
                util=m["util"],
                overhead_gib=m["overhead_gib"],
            )

    try:
        cfg = _config(repo)
    except Exception:
        return KV(None, "refused", "config를 읽을 수 없어 아키텍처를 분류하지 못했습니다")

    tc = cfg.get("text_config") or cfg
    for key, why in REFUSE.items():
        if tc.get(key) or cfg.get(key):
            return KV(None, "refused", why)

    kind, grade = _classify(tc)
    return KV(None, "unverified", f"{kind}. {grade}")


def _config(repo: str) -> dict:
    url = f"https://huggingface.co/{repo}/raw/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "runner-estimate"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def _classify(tc: dict) -> tuple[str, str]:
    """Architecture family plus how far off the config-based math was for it."""
    if tc.get("index_topk"):
        return "MLA + sparse indexer", "이 계열 실측 1개에서 18% 오차"
    if tc.get("kv_lora_rank"):
        return "MLA", "이 계열 실측 1개에서 6% 오차"
    if "layers_block_type" in tc:
        return "hybrid Mamba", "이 계열 실측 1개에서 8% 오차"
    if any(k in tc for k in ("sliding_windows", "local_layer_ids", "hybrid_layer_pattern", "layer_types")):
        return "hybrid sliding-window", "이 계열 실측 3개에서 오차 0%"
    return "plain GQA", "이 계열은 실측이 없습니다"


def report(
    weights: Weights,
    kv: KV,
    gpu: str = DEFAULT_GPU,
    count: int = DEFAULT_COUNT,
    ctx: int = DEFAULT_CTX,
    util: float = DEFAULT_UTIL,
) -> tuple[list[str], bool]:
    """Render the verdict as log lines. Returns (lines, fits)."""
    per_gpu = GPUS[gpu]
    budget = per_gpu * count
    # A measured checkpoint carries the util and overhead it actually ran at;
    # falling back to one default understates KV for the ones served at 0.92-0.95.
    measured_cfg = kv.util is not None and gpu == DEFAULT_GPU and count == DEFAULT_COUNT
    if measured_cfg:
        util = kv.util
    usable = budget * util

    out = []
    if weights.exact:
        out.append(f"  weights      {weights.gib:>9.1f} GiB  [lookup]  {weights.shards} shards, {weights.gib / count:.1f} GiB/GPU at TP{count}")
        out.append(f"  dtype        {weights.dtypes}")
        w_hi = weights.gib
    else:
        out.append(f"  weights      {weights.low:>9.1f} ~ {weights.high:.1f} GiB  [estimated range]")
        out.append(f"  basis        {weights.dtypes}")
        w_hi = weights.high

    out.append(f"  HBM          {budget:>9.1f} GiB  ({gpu.upper()} x{count}, {per_gpu} per GPU)")
    out.append(f"  usable       {usable:>9.1f} GiB  at util {util}")

    # Weights alone can settle it, as with Kimi-K3.
    if w_hi >= usable:
        out.append(f"  verdict      NO   over by {w_hi - usable:.1f} GiB on weights alone")
        return out, False

    if measured_cfg:
        lo_oh = hi_oh = kv.overhead_gib
        oh_note = f"overhead {kv.overhead_gib:.1f} GiB/GPU measured, util {util}"
    else:
        lo_oh, hi_oh = OVERHEAD_MAX, OVERHEAD_MIN
        oh_note = f"overhead {OVERHEAD_MIN}-{OVERHEAD_MAX} GiB/GPU measured band"
    free_min = usable - w_hi - lo_oh * count
    free_max = usable - w_hi - hi_oh * count
    out.append(f"  KV headroom  {free_min:>9.1f} ~ {free_max:.1f} GiB  total  ({free_min / count:.1f}-{free_max / count:.1f} per GPU, {oh_note})")

    if kv.bytes_per_token:
        # bytes_per_token is per GPU (vLLM reports both KV memory and token
        # count per rank under TP), so divide the per-GPU headroom, not the sum.
        lo = int(free_min / count * GIB / kv.bytes_per_token)
        hi = int(free_max / count * GIB / kv.bytes_per_token)
        out.append(f"  KV/token     {kv.bytes_per_token:>9,.0f} B    per GPU  [{kv.source}]  {kv.note}")
        out.append(f"  KV tokens    {lo:>9,} ~ {hi:,}")
        out.append(f"  concurrency  {lo / ctx:>9.1f} ~ {hi / ctx:.1f}x  at ctx {ctx:,}")
        out.append("  verdict      OK")
    else:
        out.append(f"  KV/token     {'unknown':>9}      [{kv.source}]  {kv.note}")
        out.append("  verdict      weights fit; KV budget not answered (no measured basis in this repo)")
    return out, True
