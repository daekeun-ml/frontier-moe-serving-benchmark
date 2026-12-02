[**English**](README.md) | [Korean](README_ko.md)

# GLM-5.2-FP8

This is a 743B-total, 39B-active MoE model with 78 MLA layers and an FP8 E4M3
block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve glm-5.2-fp8`
- **Benchmark** `python3 -m runner current bench glm-5.2-fp8 --spec off`
- **Results** vLLM `0.34.0` delivered 129.1 output tok/s with one request and 1,900.5 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify glm-5.2-fp8            # Startup, correctness, and tool calling
python3 -m runner bench glm-5.2-fp8 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is enabled by default. Set `NO_SPEC_DECODING=1` to disable it.

```bash
NO_SPEC_DECODING=1 bash uv/serve.sh             # Disable MTP
python3 -m runner bench glm-5.2-fp8 --spec off  # Benchmark without MTP
```

### Notes

- MTP greatly improves single-request performance, but lowers throughput at
  concurrency 32. Compare both configurations against the target workload.
- TPOT and ITL diverge substantially with MTP enabled. Use TPOT to assess
  perceived generation speed.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser glm47`, `--reasoning-parser glm45` |
| served-model-name | `glm-5.2-fp8` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
