[**English**](README.md) | [Korean](README_ko.md)

# Ring-2.6-1T-FP8

This is a thinking-only, 1T-total, 50B-active MoE model. It uses hybrid linear
attention and MLA and is distributed as a dynamic per-token FP8
compressed-tensors checkpoint.

[Hugging Face](https://huggingface.co/inclusionAI/Ring-2.6-1T) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify ring-2.6-1t-fp8            # Startup, correctness, and tool calling
python3 -m runner bench ring-2.6-1t-fp8 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

This model has no MTP path and was measured in a single configuration.
`--spec on` is not supported.

## Notes

- **There is no dedicated parser.** `<think>` tags remain in `content`, and
  tool calling is not supported. Clients must separate the reasoning section
  themselves.
- Throughput is the lowest in the repository, but TTFT variance is also the
  smallest.

## Configuration

| Item | Value |
|---|---|
| Parsers | None (a parser can be tested with the `REASONING_PARSER` environment variable) |
| served-model-name | `ring-2.6-1t` |
| Startup paths | uv, Docker (AWS DLC) |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
