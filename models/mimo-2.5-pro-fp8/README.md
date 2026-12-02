[**English**](README.md) | [Korean](README_ko.md)

# MiMo-V2.5-Pro-FP8

This is a 1.02T-total, 42B-active MoE model. It uses hybrid attention with
full-attention and SWA-128 layers in a 6:1 ratio and an FP8 E4M3
block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve mimo-2.5-pro-fp8`
- **Benchmark** `python3 -m runner current bench mimo-2.5-pro-fp8 --spec off`
- **Results** vLLM `0.34.0` delivered 151.2 output tok/s with one request and 1,980.1 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify mimo-2.5-pro-fp8            # Startup, correctness, and tool calling
python3 -m runner bench mimo-2.5-pro-fp8 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is disabled by default with one draft token. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # Enable MTP
python3 -m runner bench mimo-2.5-pro-fp8 --spec on  # Benchmark MTP
```

### Notes

- `MAX_MODEL_LEN` defaults to `auto` (1M). Hybrid attention leaves ample KV
  capacity even at a 1M context length.
- `GPU_UTIL` defaults to 0.95, higher than the 0.9 used by the other models.
- The server fails to start with `nvidia-cutlass-dsl` 4.6.0.
  `pyproject.toml` overrides it with 4.7.0
  ([evidence, section 9](../../troubleshooting/uv-native-setup-b200.md)).

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser mimo`, `--reasoning-parser mimo` |
| served-model-name | `mimo-v2.5-pro` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
