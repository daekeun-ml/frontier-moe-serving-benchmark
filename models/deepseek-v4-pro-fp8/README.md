English | [한국어](README_ko.md)

# DeepSeek-V4-Pro-FP8

This MoE model has 1.6T total and 49B active parameters per token. CSA and HCA compress the KV cache. The runner combines TP8 with expert parallelism.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4-Pro REVISION=b5968e9190ef611bbf34a7229255be88a0e937c1 bash scripts/download.sh
python3 -m runner current serve deepseek-v4-pro-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `deepseek-v4-pro` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (2 draft tokens), DSpark (7 draft tokens)

DSpark uses `deepseek-ai/DeepSeek-V4-Pro-DSpark`, which bundles the backbone and draft.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4-Pro-DSpark REVISION=7c09739fd136abfb70a49ec334157f65f45b52cd bash scripts/download.sh
```

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify deepseek-v4-pro-fp8
python3 -m runner current bench deepseek-v4-pro-fp8
python3 -m runner current bench deepseek-v4-pro-fp8 --use-mtp
python3 -m runner current bench deepseek-v4-pro-fp8 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark) |
|---|---:|
| S1 single request | 91.2 / 156.9 / 167.4 |
| S2 chat | 630.9 / 920.4 / 696.0 |
| S3 high load | 1,941.5 / 2,581.6 / 1,238.6 |
| S4 document summarization | 454.6 / 480.7 / 511.3 |
| S5 code generation | 638.3 / 991.7 / 982.4 |

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/) / [DSpark](bench-results-current-dspark/)).
