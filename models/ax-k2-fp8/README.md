[**English**](README.md) | [Korean](README_ko.md)

# A.X-K2-FP8

This is a 688B-total, 33B-active MoE model with 61 layers. It uses MLA and
Sparse Gated Attention, was trained with block-scaled FP8 E4M3, and is licensed
under Apache-2.0.

[Hugging Face](https://huggingface.co/skt/A.X-K2) | [August results](benchmark.md) | [Client example](client_example.py) | [vLLM backport notes](../../troubleshooting/axk2-vllm-backport.md)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve ax-k2-fp8`
- **Benchmark** `python3 -m runner current bench ax-k2-fp8 --spec off`
- **Results** vLLM `0.34.0` delivered 53.6 output tok/s with one request and 992.2 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)
- The runner ports SKT sparse attention. A generated FP8 kernel failed, so the benchmark used decode CUDA graphs with TorchInductor disabled. It retrieved the identifier from a 7,637-token prompt. [Patch](../../scripts/patch-axk2-support.sh), [retrieval result](bench-results-current-spec-off/smoke.json)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv, build DeepGEMM, and apply the axk2 backport
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify ax-k2-fp8            # Startup, correctness, and tool calling
python3 -m runner bench ax-k2-fp8 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

This model has no MTP path and was measured in a single configuration.
`--spec on` is not supported.

### Notes

- The vLLM 0.26.0 setup ports the required
  support from SKT's fork into vLLM 0.26.0. Running `uv sync` again removes the
  backport, so preflight checks for it before startup
  ([backport details](../../troubleshooting/axk2-vllm-backport.md)).
- `enable_thinking` is applied per request, but `reasoning_content` is not
  always returned. Clients should also handle responses without that field;
  see [client_example.py](client_example.py).

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser hermes`, `--reasoning-parser deepseek_v3` |
| served-model-name | `ax-k2-fp8` |
| Startup path | uv (0.26.0) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
