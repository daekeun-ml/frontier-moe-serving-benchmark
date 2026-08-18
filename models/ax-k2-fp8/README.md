[**English**](README.md) | [Korean](README_ko.md)

# A.X-K2-FP8

This is a 688B-total, 33B-active MoE model with 61 layers. It uses MLA and
Sparse Gated Attention, was trained with block-scaled FP8 E4M3, and is licensed
under Apache-2.0.

[Hugging Face](https://huggingface.co/skt/A.X-K2) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py) | [vLLM backport notes](../../troubleshooting/axk2-vllm-backport.md)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv, build DeepGEMM, and apply the axk2 backport
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify ax-k2-fp8            # Startup, correctness, and tool calling
python3 -m runner bench ax-k2-fp8 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

This model has no MTP path and was measured in a single configuration.
`--spec on` is not supported.

## Notes

- **Upstream vLLM does not support this model.** `setup.sh` ports the required
  support from SKT's fork into vLLM 0.26.0. Running `uv sync` again removes the
  backport, so preflight checks for it before startup
  ([backport details](../../troubleshooting/axk2-vllm-backport.md)).
- No Docker path is provided because the current image does not include the
  backport.
- `enable_thinking` is applied per request, but `reasoning_content` is not
  always returned. Clients should also handle responses without that field;
  see [client_example.py](client_example.py).

## Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser hermes`, `--reasoning-parser deepseek_v3` |
| served-model-name | `ax-k2-fp8` |
| Startup path | uv only |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
