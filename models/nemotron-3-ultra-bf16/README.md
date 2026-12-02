[**English**](README.md) | [Korean](README_ko.md)

# Nemotron-3-Ultra-550B-BF16

This is a 550B-total, 55B-active hybrid Transformer-Mamba MoE model using a
BF16 checkpoint.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve nemotron-3-ultra-bf16`
- **Benchmark** `python3 -m runner current bench nemotron-3-ultra-bf16 --spec off`
- **Results** vLLM `0.34.0` delivered 173.0 output tok/s with one request and 2,081.0 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify nemotron-3-ultra-bf16            # Startup, correctness, and tool calling
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is enabled by default with five draft tokens. Set `SPEC_DECODING=0` to
disable it.

```bash
SPEC_DECODING=0 bash uv/serve.sh                          # Disable MTP
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # Benchmark without MTP
```

### Notes

- **This is the only model officially validated on B200.** Its recipe YAML
  declares `hardware: b200: verified`.
- The August server accepted 16 sequences at a time. When 32 requests arrived together, 16 waited.

- MTP produced the largest gains and smallest losses in this experiment, so it
  remains enabled by default.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3` |
| served-model-name | `nemotron-3-ultra` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
