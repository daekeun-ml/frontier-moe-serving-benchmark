[**English**](README.md) | [Korean](README_ko.md)

# K-EXAONE-2.0-NVFP4

This is the NVFP4 group-16 (ModelOpt) variant of K-EXAONE 2.0, with 750B total
and 37B active parameters.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve k-exaone-2.0-nvfp4`
- **Benchmark** `python3 -m runner current bench k-exaone-2.0-nvfp4 --spec off`
- **Results** vLLM `0.34.0` delivered 175.6 output tok/s with one request and 2,699.9 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)
- The container applies a model-specific patch to load `lm_head` in BF16. [Output-layer patch](../../scripts/patch-exaone-lm-head.sh)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify k-exaone-2.0-nvfp4            # Startup, correctness, and tool calling
python3 -m runner bench k-exaone-2.0-nvfp4 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is disabled by default with one draft token. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                      # Enable MTP
python3 -m runner bench k-exaone-2.0-nvfp4 --spec on  # Benchmark MTP
```

### Notes

- **An `lm_head` patch is required.** vLLM's `exaone_moe.py` does not pass
  `prefix` to `ParallelLMHead`, causing `lm_head` to be quantized and its
  dimension to be halved from 6,144 to 3,072. `setup.sh` applies the patch and
  preflight checks that it is present
  ([evidence, section 12](../../troubleshooting/uv-native-setup-b200.md)).
- **This configuration uses vLLM nightly and PyTorch 2.13** for the same
  reason as the FP8 variant.
- MTP accepts drafts at a rate of 38.9% to 51.8%, but provides little
  throughput benefit. This differs from the FP8 variant, where no drafts are
  accepted.
- This checkpoint has the largest KV cache in the repository. The quality loss
  from 4-bit quantization was not evaluated.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser qwen3_xml`, `--reasoning-parser qwen3` |
| served-model-name | `k-exaone-2.0-nvfp4` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
