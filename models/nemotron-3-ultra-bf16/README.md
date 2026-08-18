[**English**](README.md) | [Korean](README_ko.md)

# Nemotron-3-Ultra-550B-BF16

This is a 550B-total, 55B-active hybrid Transformer-Mamba MoE model using a
BF16 checkpoint.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify nemotron-3-ultra-bf16            # Startup, correctness, and tool calling
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

MTP is enabled by default with five draft tokens. Set `SPEC_DECODING=0` to
disable it.

```bash
SPEC_DECODING=0 bash uv/serve.sh                          # Disable MTP
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # Benchmark without MTP
```

## Notes

- **This is the only model officially validated on B200.** Its recipe YAML
  declares `hardware: b200: verified`.
- `--max-num-seqs 16` is specified by the recipe; the other models use 32.
  The high TTFT in the concurrency-32 scenario results from this cap rather
  than server overload.
- MTP produced the largest gains and smallest losses in this experiment, so it
  remains enabled by default.

## Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3` |
| served-model-name | `nemotron-3-ultra` |
| Startup paths | uv, Docker (AWS DLC) |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
