English | [한국어](README_ko.md)

# MiMo-V2.5-Pro-FP8

This MoE model has 1.02T total and 42B active parameters per token. It combines full attention with a 128-token sliding window and uses FP8 E4M3 weights in 128 × 128 blocks.

[Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/tree/c3b82a1356f9b15a1b903d7840f5277ce5944e70) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=XiaomiMiMo/MiMo-V2.5-Pro REVISION=c3b82a1356f9b15a1b903d7840f5277ce5944e70 bash scripts/download.sh
python3 -m runner current serve mimo-2.5-pro-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `mimo-v2.5-pro` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (1 draft token)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify mimo-2.5-pro-fp8
python3 -m runner current bench mimo-2.5-pro-fp8
python3 -m runner current bench mimo-2.5-pro-fp8 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 151.2 / 200.2 / - |
| S2 chat | 764.5 / 952.4 / - |
| S3 high load | 1,980.1 / 2,236.7 / - |
| S4 document summarization | 494.1 / 578.8 / - |
| S5 code generation | 796.3 / 1,054.5 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).
