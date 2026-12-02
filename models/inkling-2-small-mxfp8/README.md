English | [한국어](README_ko.md)

# Inkling-2-Small-MXFP8

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef` serves MXFP8 experts with TP8. The `inkling` parser handles reasoning output and tool calls. [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8/tree/14f2cb29a5d0f4c1fda8f645fa339e936c2147a2)
- DSpark drafts seven tokens. Throughput rose from 271.3 to 359.6 tok/s for one request and fell from 3,587.3 to 3,254.5 tok/s at 32 concurrent requests.

## Serve

Run from the repository root on an eight-B200 node.

```bash
MODEL_ID=thinkingmachines/Inkling-2-Small-MXFP8 REVISION=14f2cb29a5d0f4c1fda8f645fa339e936c2147a2 bash scripts/download.sh
python3 -m runner current serve inkling-2-small-mxfp8
```

## Benchmark

If the server is running, stop it with `Ctrl+C`. Each benchmark starts its own server.

```bash
python3 -m runner current bench inkling-2-small-mxfp8 --spec off
python3 -m runner current bench inkling-2-small-mxfp8 --spec on
```

[DSpark off](bench-results-spec-off/), [DSpark on](bench-results-spec-on/), [Full report](../../reports/2026-12-02-b200.md).
