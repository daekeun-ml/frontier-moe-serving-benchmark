English | [한국어](README_ko.md)

# DeepSeek-V4.1-Flash-1017

Text-only serving uses MXFP4 experts and MXFP8 dense layers. The Engram tables stay in CPU memory.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | [Requirements](../../README.md#requirements)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

- vLLM `0.34.0`, TP8
- Use the API model name `deepseek-v4.1-flash-1017` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), DSpark (5 draft tokens)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify deepseek-v4.1-flash-1017
python3 -m runner current bench deepseek-v4.1-flash-1017
python3 -m runner current bench deepseek-v4.1-flash-1017 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 254.5 / - / 404.8 |
| S2 chat | 1,461.0 / - / 1,936.0 |
| S3 high load | 3,818.3 / - / 4,158.1 |
| S4 document summarization | 1,100.1 / - / 1,372.8 |
| S5 code generation | 1,485.7 / - / 2,294.0 |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)).

At 32 concurrent requests, DSpark raised throughput and increased p95 time to first token from 189.4 to 1,345.3 ms.
