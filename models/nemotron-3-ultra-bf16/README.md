English | [한국어](README_ko.md)

# Nemotron-3-Ultra-550B-BF16

This BF16 MoE model has 550B total and 55B active parameters per token. Its Transformer layers use an FP8 KV cache and its Mamba layers use an FP32 state cache.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 REVISION=77df655d5e9f8362164ed14dd8b48f8bce657498 bash scripts/download.sh
python3 -m runner current serve nemotron-3-ultra-bf16
```

- vLLM `0.34.0`, TP8
- Use the API model name `nemotron-3-ultra` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (5 draft tokens)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify nemotron-3-ultra-bf16
python3 -m runner current bench nemotron-3-ultra-bf16
python3 -m runner current bench nemotron-3-ultra-bf16 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 173.0 / 346.4 / - |
| S2 chat | 848.6 / 1,252.4 / - |
| S3 high load | 2,081.0 / 3,003.0 / - |
| S4 document summarization | 548.8 / 719.8 / - |
| S5 code generation | 976.6 / 2,499.3 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).
