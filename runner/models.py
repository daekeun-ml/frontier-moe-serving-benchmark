"""Model registry: one folder name resolves to weights path and served name."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_ROOT = Path(os.environ.get("MODELS_ROOT", "/opt/dlami/nvme/models")).resolve()


@dataclass(frozen=True)
class Model:
    key: str
    served_name: str
    weights: Path
    precision: str
    repo: str
    # Env var that controls speculative decoding in this model's serve.sh.
    # None means the historical shell recipe has no switch.
    spec_switch: str | None = "SPEC_DECODING"
    # Models on the nightly wheel (torch 2.13). Their numbers are not directly
    # comparable with the stable 0.26.0 models.
    nightly: bool = False
    # Draft widths for the current vLLM recipes.
    mtp_tokens: int | None = None
    dspark_tokens: int | None = None

    @property
    def root(self) -> Path:
        return REPO_ROOT / "models" / self.key

    @property
    def venv_python(self) -> Path:
        return self.root / "uv" / ".venv" / "bin" / "python"

    @property
    def venv_bin(self) -> Path:
        return self.root / "uv" / ".venv" / "bin"

    def serve_script(self, mode: str) -> Path:
        return self.root / mode / "serve.sh"

    def supports_spec_decoding(self) -> bool:
        return self.spec_switch is not None

    def decoding_methods(self) -> tuple[str, ...]:
        return tuple(name for name, width in (("mtp", self.mtp_tokens), ("dspark", self.dspark_tokens)) if width)

    def decoding_method(self, selection: str) -> str:
        if selection == "off":
            return selection
        methods = self.decoding_methods()
        if selection == "on" and methods:
            return methods[0]
        if selection not in methods:
            raise ValueError(f"{self.key}: {selection} 설정이 없습니다. 사용 가능: {', '.join(('off', *methods))}")
        return selection

    def spec_env(self, spec: str) -> dict[str, str]:
        """Env vars that turn speculative decoding on/off for this model.

        Three conventions exist across serve.sh files, so read the switch from
        the registry rather than assuming SPEC_DECODING everywhere:
          SPEC_DECODING=1 to enable, NO_SPEC_DECODING=1 to disable, or no switch.
        """
        if self.spec_switch is None:
            return {}
        if self.spec_switch == "NO_SPEC_DECODING":
            return {"NO_SPEC_DECODING": "0" if spec == "on" else "1"}
        return {"SPEC_DECODING": "1" if spec == "on" else "0"}


# Folder keys carry the precision; served_name matches --served-model-name in
# each serve.sh, and some of those predate the folder rename.
# precision was read from each checkpoint's config, not inferred from its name.
_MODELS: tuple[Model, ...] = (
    Model("ergo-mxfp4", "ergo-mxfp4", WEIGHTS_ROOT / "Ergo",
          "MXFP4 experts", "Amazon-FMR/Ergo", dspark_tokens=8),
    Model("deepseek-v4.1-flash-1017", "deepseek-v4.1-flash-1017",
          WEIGHTS_ROOT / "DeepSeek-V4.1-Flash-1017", "MXFP4 experts / MXFP8 dense",
          "deepseek-ai/DeepSeek-V4.1-Flash-1017", dspark_tokens=5),
    Model("inkling-2-small-mxfp8", "inkling-2-small-mxfp8",
          WEIGHTS_ROOT / "Inkling-2-Small-MXFP8", "MXFP8 experts",
          "thinkingmachines/Inkling-2-Small-MXFP8", dspark_tokens=7),
    Model(
        "glm-5.2-fp8",
        "glm-5.2-fp8",
        WEIGHTS_ROOT / "GLM-5.2-FP8",
        "FP8 e4m3 block [128,128]",
        "zai-org/GLM-5.2-FP8",
        spec_switch="NO_SPEC_DECODING",
        mtp_tokens=5, dspark_tokens=7,
    ),
    Model(
        "deepseek-v4-pro-fp8",
        "deepseek-v4-pro",
        WEIGHTS_ROOT / "DeepSeek-V4-Pro",
        "FP8 e4m3 block [128,128]",
        "deepseek-ai/DeepSeek-V4-Pro",
        mtp_tokens=2, dspark_tokens=7,
    ),
    Model(
        "mimo-2.5-pro-fp8",
        "mimo-v2.5-pro",
        WEIGHTS_ROOT / "MiMo-V2.5-Pro",
        "FP8 e4m3 block [128,128]",
        "XiaomiMiMo/MiMo-V2.5-Pro",
        mtp_tokens=1,
    ),
    Model(
        "ring-2.6-1t-fp8",
        "ring-2.6-1t",
        WEIGHTS_ROOT / "Ring-2.6-1T",
        "FP8 dynamic per-token (compressed-tensors)",
        "inclusionAI/Ring-2.6-1T",
        spec_switch=None,
        mtp_tokens=1,
    ),
    Model(
        "inkling-nvfp4",
        "inkling-nvfp4",
        WEIGHTS_ROOT / "Inkling-NVFP4",
        "NVFP4 group 16 (modelopt)",
        # The BF16 source checkpoint in thinkingmachines/Inkling is 1773.9 GiB
        # and does not fit in the 1432.5 GiB available on 8xB200.
        "thinkingmachines/Inkling-NVFP4",
        mtp_tokens=1,
    ),
    Model(
        "nemotron-3-ultra-bf16",
        "nemotron-3-ultra",
        WEIGHTS_ROOT / "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        "BF16",
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
        mtp_tokens=5,
    ),
    Model(
        "ax-k2-fp8",
        "ax-k2-fp8",
        WEIGHTS_ROOT / "A.X-K2",
        "FP8 e4m3 block [128,128] (native FP8 학습)",
        "skt/A.X-K2",
        # The config sets num_nextn_predict_layers=0, so there is no MTP path.
        spec_switch=None,
        dspark_tokens=5,
    ),
    Model(
        "k-exaone-2.0-fp8",
        "k-exaone-2.0-fp8",
        WEIGHTS_ROOT / "K-EXAONE-2.0-750B-A37B-FP8",
        "FP8 e4m3 block [128,128]",
        "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8",
        nightly=True,
        mtp_tokens=1,
    ),
    Model(
        "k-exaone-2.0-nvfp4",
        "k-exaone-2.0-nvfp4",
        WEIGHTS_ROOT / "K-EXAONE-2.0-750B-A37B-NVFP4",
        "NVFP4 group 16 (modelopt)",
        "LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4",
        nightly=True,
        mtp_tokens=1,
    ),
)

BY_KEY = {m.key: m for m in _MODELS}


def get(name: str) -> Model:
    """Resolve a folder name or a models/<name> path to a Model."""
    key = Path(name.rstrip("/")).name
    try:
        return BY_KEY[key]
    except KeyError:
        raise SystemExit(f"알 수 없는 모델: {key}\n사용 가능: {', '.join(BY_KEY)}") from None


def all_models() -> tuple[Model, ...]:
    return _MODELS
