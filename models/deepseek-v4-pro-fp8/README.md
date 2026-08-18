[**English**](README.md) | [Korean](README_ko.md)

# DeepSeek-V4-Pro-FP8

This is a 1.6T-total, 49B-active MoE model. It compresses attention with CSA
and HCA and uses an FP8 E4M3 block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | [Benchmark results and analysis](benchmark.md) | [Client example](client_example.py)

## Start the Server

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify deepseek-v4-pro-fp8            # Startup, correctness, and tool calling
python3 -m runner bench deepseek-v4-pro-fp8 --spec off  # Run the five benchmark scenarios
```

## Speculative Decoding (MTP)

MTP is disabled by default with two draft tokens. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                       # Enable MTP
python3 -m runner bench deepseek-v4-pro-fp8 --spec on  # Benchmark MTP
```

## Notes

- This is the only model in the repository that also uses expert parallelism
  (`--enable-expert-parallel`).
- The MoE backend is `deep_gemm_mega_moe`, as specified by vLLM's Blackwell
  recipe.
- Its KV cost per token is the lowest in the set, but the large weights leave
  a relatively small total KV budget.

## Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser deepseek_v4`, `--reasoning-parser deepseek_v4`, `--tokenizer-mode deepseek` |
| served-model-name | `deepseek-v4-pro` |
| Startup paths | uv, Docker (AWS DLC) |

`uv/serve.sh` documents the reason for each flag. Defaults can be overridden
with environment variables such as `MODEL_DIR`, `MAX_MODEL_LEN`,
`MAX_NUM_SEQS`, `TP`, and `PORT`.

Some model-card or recipe defaults were changed to keep measurement conditions
consistent. Those changes and their rationale are also documented in
`serve.sh`.
