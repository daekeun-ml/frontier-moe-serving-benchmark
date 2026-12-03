English | [한국어](README_ko.md)

# GLM-5.2-FP8

This MoE model has 743B total and 39B active parameters per token. Its 78 MLA layers use block-scaled FP8 E4M3 weights (128 × 128) and an FP8 KV cache.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8/tree/f33c6dc501ee5a2c7e35155653b1b1abbc320951) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=zai-org/GLM-5.2-FP8 REVISION=f33c6dc501ee5a2c7e35155653b1b1abbc320951 bash scripts/download.sh
python3 -m runner current serve glm-5.2-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `glm-5.2-fp8` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (5 draft tokens), DSpark (7 draft tokens)

DSpark uses the separate `RedHatAI/GLM-5.2-speculator.dspark` draft.

```bash
MODEL_ID=RedHatAI/GLM-5.2-speculator.dspark REVISION=cc714308fc4ad68b667a6a71bbf2a344c2ef903b bash scripts/download.sh
```

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify glm-5.2-fp8
python3 -m runner current bench glm-5.2-fp8
python3 -m runner current bench glm-5.2-fp8 --use-mtp
python3 -m runner current bench glm-5.2-fp8 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark) |
|---|---:|
| S1 single request | 129.1 / 270.4 / 219.5 |
| S2 chat | 709.2 / 962.8 / 809.3 |
| S3 high load | 1,900.5 / 2,311.2 / 1,922.2 |
| S4 document summarization | 477.6 / 561.8 / 507.5 |
| S5 code generation | 747.9 / 1,109.7 / 917.6 |

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/) / [DSpark](bench-results-current-dspark/)).
