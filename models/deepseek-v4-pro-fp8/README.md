[**English**](README.md) | [Korean](README_ko.md)

# DeepSeek-V4-Pro-FP8

This is a 1.6T-total, 49B-active MoE model. It compresses attention with CSA
and HCA and uses an FP8 E4M3 block-[128,128] checkpoint.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | [August results](benchmark.md) | [Client example](client_example.py)

## December B200 commands

Run either command from the repository root.

- **Serve** `python3 -m runner current serve deepseek-v4-pro-fp8`
- **Benchmark** `python3 -m runner current bench deepseek-v4-pro-fp8 --spec off`
- **Results** vLLM `0.34.0` delivered 91.2 output tok/s with one request and 1,941.5 tok/s with 32 concurrent requests. [December measurements](bench-results-current-spec-off/)

## August environment and commands

```bash
cd uv && bash setup.sh  # First run: create the venv and build DeepGEMM
bash serve.sh           # Port 8000
```

Run validation and benchmarks with `runner` from the repository root.

```bash
python3 -m runner verify deepseek-v4-pro-fp8            # Startup, correctness, and tool calling
python3 -m runner bench deepseek-v4-pro-fp8 --spec off  # Run the five benchmark scenarios
```

### Speculative Decoding (MTP)

MTP is disabled by default with two draft tokens. Set `SPEC_DECODING=1` to
enable it.

```bash
SPEC_DECODING=1 bash uv/serve.sh                       # Enable MTP
python3 -m runner bench deepseek-v4-pro-fp8 --spec on  # Benchmark MTP
```

### Notes

- This is the only model in the repository that also uses expert parallelism
  (`--enable-expert-parallel`).
- The MoE backend is `deep_gemm_mega_moe`, as specified by vLLM's Blackwell
  recipe.
- Its KV cost per token is the lowest in the set, but the large weights leave
  a relatively small total KV budget.

### Configuration

| Item | Value |
|---|---|
| Parsers | `--tool-call-parser deepseek_v4`, `--reasoning-parser deepseek_v4`, `--tokenizer-mode deepseek` |
| served-model-name | `deepseek-v4-pro` |
| Startup paths | uv, Docker (AWS DLC) |

See the [uv launch script](uv/serve.sh) for environment variables and flag defaults.
