[**English**](README.md) | [Korean](README_ko.md)

# Inkling-NVFP4

This is a 975B-total, 41B-active multimodal MoE model. It uses relative
attention and short convolution and is distributed as an NVFP4 group-16
(ModelOpt) checkpoint.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-NVFP4) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve inkling-nvfp4`
- **Benchmark** `python3 -m runner current bench inkling-nvfp4 --spec off`
- **Results** vLLM `0.35.0rc1.dev16+g1b7ddf0ef` delivered 171.3 output tok/s with one request and 2,869.4 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)
- The FA4 relative-attention warmup failed on 0.34.0 with CUDA error 700. The benchmark used the 0.35 nightly.

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify inkling-nvfp4            # Startup, correctness, and tool calling
python3 -m runner bench inkling-nvfp4 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is disabled by default with one draft token. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                 # Enable MTP
python3 -m runner bench inkling-nvfp4 --spec on  # Benchmark MTP
```

### Notes

- **The BF16 source checkpoint does not fit on 8xB200.**
  `thinkingmachines/Inkling` contains 1,773.9 GiB of weights, and the vLLM
  recipe also directs Blackwell users to the NVFP4 checkpoint.
- The uv path requires `scipy` to start. The vision tower needs it, but it is
  not included in vLLM's dependencies.
- vLLM 0.26.0 allows exactly one draft token. The Blackwell recipe specifies
  eight, but this version fails with
  `Inkling MTP currently supports exactly one speculative token`.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser inkling`, `--reasoning-parser inkling`, `--tokenizer-mode inkling` |
| served-model-name | `inkling-nvfp4` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
