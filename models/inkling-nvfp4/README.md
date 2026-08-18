[**English**](README.md) | [Korean](README_ko.md)

# Inkling-NVFP4

This is a 975B-total, 41B-active multimodal MoE model. It uses relative
attention and short convolution and is distributed as an NVFP4 group-16
(ModelOpt) checkpoint.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-NVFP4) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify inkling-nvfp4            # Startup, correctness, and tool calling
python3 -m runner bench inkling-nvfp4 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

MTP is disabled by default with one draft token. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                 # Enable MTP
python3 -m runner bench inkling-nvfp4 --spec on  # Benchmark MTP
```

## Notes

- **The BF16 source checkpoint does not fit on 8xB200.**
  `thinkingmachines/Inkling` contains 1,773.9 GiB of weights, and the vLLM
  recipe also directs Blackwell users to the NVFP4 checkpoint.
- The uv path requires `scipy` to start. The vision tower needs it, but it is
  not included in vLLM's dependencies.
- vLLM 0.26.0 allows exactly one draft token. The Blackwell recipe specifies
  eight, but this version fails with
  `Inkling MTP currently supports exactly one speculative token`.

## Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser inkling`, `--reasoning-parser inkling`, `--tokenizer-mode inkling` |
| served-model-name | `inkling-nvfp4` |
| Startup paths | uv, Docker (AWS DLC) |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
