[**English**](README.md) | [Korean](README_ko.md)

# GLM-5.2-FP8

This is a 743B-total, 39B-active MoE model with 78 MLA layers and an FP8 E4M3
block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify glm-5.2-fp8            # Startup, correctness, and tool calling
python3 -m runner bench glm-5.2-fp8 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

MTP is enabled by default. Set `NO_SPEC_DECODING=1` to disable it.

```bash
NO_SPEC_DECODING=1 bash uv/serve.sh             # Disable MTP
python3 -m runner bench glm-5.2-fp8 --spec off  # Benchmark without MTP
```

## Notes

- MTP greatly improves single-request performance, but lowers throughput at
  concurrency 32. Compare both configurations against the target workload.
- TPOT and ITL diverge substantially with MTP enabled. Use TPOT to assess
  perceived generation speed.

## Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser glm47`, `--reasoning-parser glm45` |
| served-model-name | `glm-5.2-fp8` |
| Startup paths | uv, Docker (AWS DLC) |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
