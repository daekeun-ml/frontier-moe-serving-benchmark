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
import re
import sys
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import log

GIB = 1024**3
API = "https://huggingface.co/api/models"
CALIBRATION = Path(__file__).parent / "calibration.json"

# What vLLM can actually carve a KV budget from, not the marketing capacity.
# Two entries are measured: B200 (nvidia-smi 183,359 MiB = 179.06 GiB, vLLM sees
# 178.34) and RTX 6000 Pro (nvidia-smi 97.9 GiB). The rest apply B200's 0.4%
# reservation ratio to the capacity nvidia-smi reports, so treat them as
# estimates. The RTX 6000 Pro figure started at 95.2 from spec and was 2.7 GiB
# low, which is the size of error to expect from the unmeasured rows.
GPUS: dict[str, tuple[float, str, bool]] = {
    #                usable GiB   label                     measured
    "l40s":         (44.8,       "L40S 48GB",               False),
    "rtx6000pro":   (97.5,       "RTX 6000 Pro Blackwell",  True),
    "a100":         (79.7,       "A100 80GB",               False),
    "h100":         (79.3,       "H100 80GB",               False),
    "h200":         (139.9,      "H200 141GB",              False),
    "b200":         (178.34,     "B200",                    True),
    "b300":         (286.9,      "B300",                    False),
}

# Available GPU counts on one EC2 instance, ordered from smallest to largest.
# G6e has no 2-GPU size; G7e has distinct 2-GPU and 4-GPU sizes.
AWS_INSTANCES: dict[str, tuple[tuple[int, str], ...]] = {
    "l40s": (
        (1, "g6e.xlarge"),
        (4, "g6e.12xlarge"),
        (8, "g6e.48xlarge"),
    ),
    "rtx6000pro": (
        (1, "g7e.2xlarge"),
        (2, "g7e.12xlarge"),
        (4, "g7e.24xlarge"),
        (8, "g7e.48xlarge"),
    ),
    "a100": ((8, "p4de.24xlarge"),),
    "h100": (
        (1, "p5.4xlarge"),
        (8, "p5.48xlarge"),
    ),
    "h200": ((8, "p5e.48xlarge"),),
    "b200": ((8, "p6-b200.48xlarge"),),
    "b300": ((8, "p6-b300.48xlarge"),),
}
DEFAULT_GPU = "b200"
DEFAULT_COUNT = 8
# One node holds at most this many GPUs, so anything needing more is
# multi-node and out of scope for this repo.
MAX_PER_NODE = 8
DEFAULT_CTX = 131072
DEFAULT_UTIL = 0.9

# Per-GPU cost beyond weights and KV: activation peak, communication buffers,
# CUDA graphs. Measured 2.78-13.17 GiB across the 9 checkpoints (median 5.3), a
# 4.7x spread, so it is a band rather than a constant.
#
# Those nine are all TP8. The one TP2 datapoint (DeepSeek-V4-Flash on 2x RTX
# 6000 Pro) came out at 4.26 GiB, near the bottom of the band, which is why the
# GPU count is reported as a range: applying only the conservative end had
# called that working 2-GPU setup impossible.
OVERHEAD_MIN, OVERHEAD_MAX = 2.8, 13.2

# Architectures where computing KV from config was verified wrong by a wide
# enough margin that reporting a number would mislead. Detected by config key.
REFUSE = {
    "num_kv_heads_for_linear_attn": "mixes linear attention (verified 0.13x on Ring)",
    "use_sconv": "has a short-convolution cache (verified 2.52x on Inkling)",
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
    # GPU count the bytes_per_token was measured at. For GQA the cache is
    # sharded by kv heads, so a per-GPU figure does not carry to another TP
    # size; the KV column is therefore reported at this count, not extrapolated.
    tp: int | None = None


# Anything but a model page: rejected with a specific message rather than a 404.
_NOT_A_MODEL = {"datasets": "dataset", "spaces": "Space", "docs": "docs page",
                "blog": "blog post", "papers": "paper page", "collections": "collection"}
# Path segments the browser adds when you are not on the model's landing page.
_SUBPAGES = {"tree", "blob", "resolve", "commits", "commit", "discussions",
             "settings", "raw", "edit", "upload", "compare"}


def parse_repo(text: str) -> str:
    """Accept a HuggingFace URL or a bare repo id and return the repo id.

    People generally have the browser URL, not the id, so pasting the address
    bar has to work: with or without scheme, on hf.co, and from a subpage like
    /tree/main or /blob/main/config.json.
    """
    raw = text.strip().strip("\"'").rstrip("/")
    if not raw:
        raise LookupError("nothing entered")

    body = re.sub(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/", "", raw, flags=re.I)
    body = body.split("?")[0].split("#")[0]
    parts = [seg for seg in body.split("/") if seg]

    if parts and parts[0].lower() in _NOT_A_MODEL:
        raise LookupError(f"that is a {_NOT_A_MODEL[parts[0].lower()]} URL, not a model: {raw}")

    # Drop /tree/main, /blob/main/config.json and friends.
    for i, seg in enumerate(parts):
        if seg in _SUBPAGES:
            parts = parts[:i]
            break

    if not parts or len(parts) > 2:
        raise LookupError(f"not a recognisable model URL or repo id: {raw}")
    return "/".join(parts)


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
        raise LookupError(f"{repo}: no safetensors files")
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
        raise LookupError(f"no measured basis for {precision}. available: {known}")
    low = params_b * 1e9 * band["min"] / GIB
    high = params_b * 1e9 * band["max"] / GIB
    return Weights(
        gib=(low + high) / 2, shards=0, exact=False, low=low, high=high,
        dtypes=f"{band['min']}-{band['max']} bytes/param, from {band['n']} measured {precision} checkpoints",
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
                tp=m.get("tp"),
            )

    try:
        cfg = _config(repo)
    except Exception:
        return KV(None, "refused", "could not read config, so the architecture is unknown")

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
        return "MLA + sparse indexer", "18% off on the 1 measured model of this kind"
    if tc.get("kv_lora_rank"):
        return "MLA", "6% off on the 1 measured model of this kind"
    if "layers_block_type" in tc:
        return "hybrid Mamba", "8% off on the 1 measured model of this kind"
    if any(k in tc for k in ("sliding_windows", "local_layer_ids", "hybrid_layer_pattern", "layer_types")):
        return "hybrid sliding-window", "0% off on the 3 measured models of this kind"
    return "plain GQA", "no measured model of this kind"


def _min_gpus(weights_gib: float, per_gpu: float, util: float, overhead: float) -> int | None:
    """Fewest GPUs whose usable memory holds the weights plus per-GPU overhead.

    Returns None when even a full node is not enough, since this repo only
    covers single-node serving.
    """
    for n in range(1, MAX_PER_NODE + 1):
        if n * (per_gpu * util - overhead) >= weights_gib:
            return n
    return None


def _min_gpu_range(
    weights_gib: float, per_gpu: float, util: float, overhead: float | None
) -> tuple[int | None, int | None]:
    """(optimistic, conservative) GPU counts.

    A measured checkpoint has one known overhead, so both ends agree. Otherwise
    the measured band is applied at both ends, and the two answers can differ by
    a card -- reporting only the conservative one would have called a working
    2-GPU setup impossible.
    """
    if overhead is not None:
        n = _min_gpus(weights_gib, per_gpu, util, overhead)
        return n, n
    return (_min_gpus(weights_gib, per_gpu, util, OVERHEAD_MIN),
            _min_gpus(weights_gib, per_gpu, util, OVERHEAD_MAX))


def _aws_instance(gpu: str, low: int | None, high: int | None) -> str:
    """Smallest EC2 size that satisfies the conservative GPU-count estimate."""
    if low is None or high is None:
        return "-"
    for gpu_count, instance_type in AWS_INSTANCES[gpu]:
        if gpu_count >= high:
            return f"{instance_type} ({gpu_count} GPU)"
    return "-"


def _w(text: str) -> int:
    """Display width, counting Hangul/CJK as two columns."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int, right: bool = False) -> str:
    gap = " " * max(0, width - _w(text))
    return gap + text if right else text + gap


def fit_table(
    weights: Weights,
    kv: KV,
    ctx: int = DEFAULT_CTX,
    util: float = DEFAULT_UTIL,
) -> tuple[list[str], bool]:
    """Per-GPU fit verdict across every GPU in GPUS. Returns (lines, fits anywhere).

    Weights settle most cases, so they get their own column. KV appears only
    when this checkpoint has a measured bytes/token: deriving it from config
    was verified wrong by up to 8x, so no number is invented here.
    """
    w = weights.gib if weights.exact else weights.high
    # Measured checkpoints carry the overhead they actually ran at. For the rest
    # the band is applied at both ends, so the GPU count comes out as a range.
    eff_util = kv.util if kv.util is not None else util
    overhead = kv.overhead_gib if kv.overhead_gib is not None else OVERHEAD_MAX

    out = []
    if weights.exact:
        out.append(f"weights  {w:,.1f} GiB  [lookup]  {weights.shards} shards, {weights.dtypes}")
    else:
        out.append(f"weights  {weights.low:,.1f} ~ {weights.high:,.1f} GiB  [estimated range]")
        out.append(f"         {weights.dtypes}")
    out.append("")

    # Two columns per GPU: the fewest cards that hold the weights, and a full
    # node. The minimum tells you what you can get away with; the full node is
    # what you would actually run, and is what the measurements here used.
    # KV is shown at the GPU count it was measured at, so nothing is
    # extrapolated across TP sizes.
    kv_n = kv.tp or MAX_PER_NODE
    cols = [
        ("GPU", 24, False),
        ("per GPU", 9, True),
        ("min", 7, True),
        ("  AWS EC2 instance", 30, False),
        ("free", 9, True),
    ]
    if kv.bytes_per_token:
        cols += [(f"KV @{kv_n}", 12, True), ("concurrent", 12, True)]
    else:
        cols += [(f"free @{MAX_PER_NODE}", 10, True)]
    cols += [("  verdict", 14, False)]

    rows = []
    fits_anywhere = False
    for gpu, (per_gpu, label, measured) in GPUS.items():
        lo, hi = _min_gpu_range(w, per_gpu, eff_util, kv.overhead_gib)
        n = lo  # the optimistic end is what decides whether it fits at all
        name = label if measured else label + " *"
        aws_instance = "  " + _aws_instance(gpu, lo, hi)
        # Per-GPU headroom is what bounds KV: under TP the cache is sharded,
        # not replicated, and vLLM reports both KV memory and token count per
        # rank. Multiplying by the GPU count would overstate it n-fold.
        #
        # KV is quoted at the TP the bytes/token was measured at. A GPU needing
        # more cards than that cannot be evaluated from this datapoint, so it
        # gets a dash instead of a number extrapolated across TP sizes.
        kv_gpus = kv_n if kv.bytes_per_token else MAX_PER_NODE
        full = per_gpu * eff_util - overhead - w / kv_gpus

        # "3" when both ends agree, "2-3" when the overhead band straddles a card.
        count = str(lo) if lo == hi else (f"{lo}-{hi}" if hi else f"{lo}+")

        if n is None:
            # Shortfall at the optimistic end, which is the same overhead the
            # min column used. Sign comes from the value, not a literal "-".
            oh_lo = overhead if kv.overhead_gib is not None else OVERHEAD_MIN
            short = w - MAX_PER_NODE * (per_gpu * eff_util - oh_lo)
            cells = [
                name,
                f"{per_gpu:.1f}",
                f">{MAX_PER_NODE}",
                aws_instance,
                f"{-short:,.0f}",
            ]
            cells += ["-", "-"] if kv.bytes_per_token else ["-"]
            cells += ["  NO"]
        else:
            fits_anywhere = True
            oh = overhead if kv.overhead_gib is not None else OVERHEAD_MIN
            cells = [
                name,
                f"{per_gpu:.1f}",
                count,
                aws_instance,
                f"{(per_gpu * eff_util - oh - w / n) * n:+,.0f}",
            ]
            if kv.bytes_per_token:
                if n > kv_gpus or full <= 0:
                    cells += ["-", "-"]
                else:
                    tokens = int(full * GIB / kv.bytes_per_token)
                    cells += [f"{tokens:,}", f"{tokens / ctx:.1f}x"]
            else:
                cells += [f"{full * MAX_PER_NODE:+,.0f}"]
            cells += [f"  OK ({count} GPU)"]
        rows.append(cells)

    out.append("".join(_pad(h, wd, r) for h, wd, r in cols))
    out.append("-" * sum(wd for _, wd, _ in cols))
    for cells in rows:
        out.append("".join(_pad(c, wd, r) for c, (_, wd, r) in zip(cells, cols)))

    out.append("")
    if kv.overhead_gib is not None:
        oh_note = f"overhead {overhead:.1f} GiB/GPU (measured on this model)"
    else:
        oh_note = f"overhead {OVERHEAD_MIN}-{OVERHEAD_MAX} GiB/GPU (measured band)"
    out.append(f"basis    util {eff_util}, {oh_note}, max {MAX_PER_NODE} GPUs per node")
    out.append("         * is spec-derived; B200 and RTX 6000 Pro are measured")
    out.append("         AWS EC2 = smallest listed instance for the conservative min count")
    out.append("                   (availability varies by Region)")
    out.append("         min = fewest GPUs holding the weights, a range means the")
    out.append("               overhead band straddles a card. free is at the low end")
    out.append("         overhead is mostly from TP8; the one TP2 datapoint came out at 4.3")
    if kv.bytes_per_token:
        out.append(f"KV       {kv.bytes_per_token:,.0f} B/token per GPU  [{kv.source}]  {kv.note}")
        out.append(f"         KV @{kv_n} and concurrent are at TP{kv_n}, ctx {ctx:,}, as measured")
    else:
        out.append(f"KV       unknown  [{kv.source}]  {kv.note}")
        out.append("         No measured basis, so KV is left unanswered. Read the weights verdict only")
    return out, fits_anywhere


def emphasise(line: str) -> str:
    """Colour verdicts and evidence labels when stdout is a terminal.

    The table is printed rather than logged, so it needs its own colouring;
    log.py only formats records going through the logger.
    """
    if not log.supports_colour(sys.stdout):
        return line
    for pattern, name in (
        (r"\bOK\b", "green"), (r"\bNO\b", "red"),
        (r"\[lookup\]", "green"), (r"\[measured\]", "green"),
        (r"\[unverified\]", "yellow"), (r"\[refused\]", "yellow"),
        (r"\[estimated range\]", "yellow"),
    ):
        line = re.sub(pattern, lambda m: f"{log._C['bold']}{log._C[name]}{m.group(0)}{log._C['reset']}", line)
    # Dim the trailing note block so the table itself reads first.
    if line.startswith(("basis", "KV", "         ")):
        line = f"{log._C['dim']}{line}{log._C['reset']}"
    return line
