English | [한국어](README_ko.md)

# DeepSeek-V4.1-Flash-1017

- vLLM 0.34.0 serves MXFP4 experts and MXFP8 dense layers with TP8. This profile serves text and places the Engram tables in CPU memory. [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
- DSpark drafts five tokens. At 32 concurrent requests, throughput rose from 3,818.3 to 4,158.1 tok/s and p95 time to first token rose from 189.4 to 1,345.3 ms.

## Serve

Run from the repository root on an eight-B200 node.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

## Benchmark

If the server is running, stop it with `Ctrl+C`. Each benchmark starts its own server.

```bash
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec off
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec on
```

[DSpark off](bench-results-spec-off/), [DSpark on](bench-results-spec-on/), [Full report](../../reports/2026-12-02-b200.md).
