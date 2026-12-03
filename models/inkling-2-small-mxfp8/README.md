English | [한국어](README_ko.md)

# Inkling-2-Small-MXFP8

The MXFP8 experts run with TP8. The `inkling` parser handles reasoning output and tool calls.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8/tree/14f2cb29a5d0f4c1fda8f645fa339e936c2147a2) | [Requirements](../../README.md#requirements)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=thinkingmachines/Inkling-2-Small-MXFP8 REVISION=14f2cb29a5d0f4c1fda8f645fa339e936c2147a2 bash scripts/download.sh
python3 -m runner current serve inkling-2-small-mxfp8
```

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef`, TP8
- Use the API model name `inkling-2-small-mxfp8` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), DSpark (7 draft tokens)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify inkling-2-small-mxfp8
python3 -m runner current bench inkling-2-small-mxfp8
python3 -m runner current bench inkling-2-small-mxfp8 --use-dspark
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 271.3 / - / 359.6 |
| S2 chat | 1,437.1 / - / 1,398.6 |
| S3 high load | 3,587.3 / - / 3,254.5 |
| S4 document summarization | 1,110.8 / - / 1,122.2 |
| S5 code generation | 1,500.0 / - / 1,691.9 |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)).
