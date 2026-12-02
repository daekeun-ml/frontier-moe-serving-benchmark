English | [한국어](README_ko.md)

# Amazon Ergo

- The Amazon FMR vLLM build serves MXFP4 experts with TP8 and EP8. Global attention uses an FP8 KV cache. [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo/tree/368c86648a928e769539f3f720a42aa85450d1eb)
- DSpark uses a separate model to draft eight tokens. At 32 concurrent requests, output throughput rose from 1,858.7 to 2,482.3 tok/s.

## Serve

Run from the repository root on an eight-B200 node.

```bash
MODEL_ID=Amazon-FMR/Ergo REVISION=368c86648a928e769539f3f720a42aa85450d1eb bash scripts/download.sh
python3 -m runner current serve ergo-mxfp4
```

## Benchmark

If the server is running, stop it with `Ctrl+C`. Each benchmark starts its own server.

Download the draft checkpoint before enabling DSpark.

```bash
MODEL_ID=Amazon-FMR/Ergo-dspark REVISION=dd6ea892381880c614a3b6167efb37ebd6dc781f bash scripts/download.sh
```

```bash
python3 -m runner current bench ergo-mxfp4 --spec off
python3 -m runner current bench ergo-mxfp4 --spec on
```

[DSpark off](bench-results-spec-off/), [DSpark on](bench-results-spec-on/), [Full report](../../reports/2026-12-02-b200.md).
