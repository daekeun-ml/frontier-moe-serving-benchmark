English | [한국어](README_ko.md)

# A.X-K2-FP8

This 61-layer MoE model has 688B total and 33B active parameters per token. It combines MLA and sparse gated attention, was trained in block-scaled FP8, and is licensed under Apache-2.0.

[Hugging Face](https://huggingface.co/skt/A.X-K2/tree/52db6630c21d47cee9abdf126d121d4d3abefb33) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=skt/A.X-K2 REVISION=52db6630c21d47cee9abdf126d121d4d3abefb33 bash scripts/download.sh
python3 -m runner current serve ax-k2-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `ax-k2-fp8` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), DSpark (5 draft tokens)

The container applies the SKT sparse-attention patch and uses decode CUDA graphs with TorchInductor disabled. DSpark uses `skt/A.X-K2-DSpark` with synchronous scheduling. [Patch](../../scripts/patch-axk2-support.sh) | [7,637-token retrieval check](bench-results-current-spec-off/smoke.json)

```bash
MODEL_ID=skt/A.X-K2-DSpark REVISION=0b278334dfce313dd54dca45b79c5df40f7bf212 bash scripts/download.sh
```

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify ax-k2-fp8
python3 -m runner current bench ax-k2-fp8
python3 -m runner current bench ax-k2-fp8 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 53.6 / - / 87.6 |
| S2 chat | 295.8 / - / 316.9 |
| S3 high load | 992.2 / - / 576.0 |
| S4 document summarization | 164.2 / - / 270.9 |
| S5 code generation | 331.9 / - / 380.2 |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [DSpark](bench-results-current-dspark/)).
