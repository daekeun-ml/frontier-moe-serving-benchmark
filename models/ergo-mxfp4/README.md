English | [한국어](README_ko.md)

# Amazon Ergo

The Amazon FMR build runs MXFP4 experts with TP8 and EP8. Global attention uses an FP8 KV cache.

[Hugging Face](https://huggingface.co/Amazon-FMR/Ergo/tree/368c86648a928e769539f3f720a42aa85450d1eb) | [Requirements](../../README.md#requirements)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=Amazon-FMR/Ergo REVISION=368c86648a928e769539f3f720a42aa85450d1eb bash scripts/download.sh
python3 -m runner current serve ergo-mxfp4
```

- vLLM `0.1.dev26190+g7fd7b0f93.d20261201`, TP8
- Use the API model name `ergo-mxfp4` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), DSpark (8 draft tokens)

DSpark uses the separate `Amazon-FMR/Ergo-dspark` draft.

```bash
MODEL_ID=Amazon-FMR/Ergo-dspark REVISION=dd6ea892381880c614a3b6167efb37ebd6dc781f bash scripts/download.sh
```

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify ergo-mxfp4
python3 -m runner current bench ergo-mxfp4
python3 -m runner current bench ergo-mxfp4 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 98.0 / - / 201.4 |
| S2 chat | 647.4 / - / 1,023.7 |
| S3 high load | 1,858.7 / - / 2,482.3 |
| S4 document summarization | 523.8 / - / 741.7 |
| S5 code generation | 665.7 / - / 1,280.0 |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)).
