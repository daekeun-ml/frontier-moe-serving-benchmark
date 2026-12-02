[**English**](README.md) | [Korean](README_ko.md)

# K-EXAONE-2.0-FP8

This is a 750B-total, 37B-active, 78-layer MoE model using an FP8 E4M3
block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve k-exaone-2.0-fp8`
- **Benchmark** `python3 -m runner current bench k-exaone-2.0-fp8 --spec off`
- **Results** vLLM `0.34.0` delivered 84.4 output tok/s with one request and 1,305.8 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)
- On the 40 long-input requests, p95 time to first token was 7,054.8 ms. A repeat after restarting the server measured 788.7 ms. [Repeat measurements](../../reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify k-exaone-2.0-fp8            # Startup, correctness, and tool calling
python3 -m runner bench k-exaone-2.0-fp8 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is disabled by default with one draft token. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # Enable MTP
python3 -m runner bench k-exaone-2.0-fp8 --spec on  # Benchmark MTP
```

### Notes

- **This configuration uses vLLM nightly and PyTorch 2.13.** Stable vLLM
  0.26.0 registers `ExaoneMoEForCausalLM` and cannot interpret this
  checkpoint's `ExaoneMoeForCausalLM`. Its performance numbers should not be
  compared directly with models that use different vLLM and PyTorch versions.
- **MTP does not function for this checkpoint.** The measured acceptance rate
  is 0.0%, ITL/TPOT is 1.00, and every scenario gets slower. This is the only
  such case in the repository.
- `--moe-backend deep_gemm` is explicit. The `flashinfer_trtllm` backend
  selected by `auto` fails with this block-scaled FP8 MoE configuration.
- `CUDAGRAPH_MODE` is `FULL_DECODE_ONLY`. The model README warns of generation
  collapse on B200, so prefill graphs are excluded.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser qwen3_xml`, `--reasoning-parser qwen3` |
| served-model-name | `k-exaone-2.0-fp8` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
