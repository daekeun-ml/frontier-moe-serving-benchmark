English | [한국어](README_ko.md)

# Frontier MoE Serving & Benchmarking

We served 12 MoE checkpoints with vLLM on a single node with eight NVIDIA B200 GPUs. On December 2, 2026, **all 5,250 measured requests succeeded**, generating **1.5 million output tokens**. All 12 checkpoints passed arithmetic, reasoning output and tool-call checks. [Five-scenario benchmark report (Korean)](reports/2026-12-02-b200.md)

## DSpark performance on the three new models

DSpark is a speculative decoding method that drafts tokens for the model to verify. Values below are aggregate output tokens per second with 200 input and 200 output tokens per request.

| Model and setup | 1 concurrent request, off → on | 32 concurrent requests, off → on | Change at 32 |
|---|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README.md) | 98.0 → 201.4 | 1,858.7 → 2,482.3 | +33.6% |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README.md) | 254.5 → 404.8 | 3,818.3 → 4,158.1 | +8.9% |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README.md) | 271.3 → 359.6 | 3,587.3 → 3,254.5 | -9.3% |

- **DeepSeek** had the highest throughput at 32 concurrent requests. With DSpark enabled, its p95 time to first token rose from 189.4 ms to 1,345.3 ms.
- **Nine existing checkpoints** ran the same five scenarios with speculative decoding off. [December results for all nine](reports/2026-12-02-b200.md#기존-모델-9개)

## Getting started

Use a Linux amd64 host with eight B200 GPUs, Docker and NVIDIA Container Toolkit. Run the commands from the repository root. Weights default to `/opt/dlami/nvme/models`.

**Serve DeepSeek**

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

**Benchmark both settings.** Each benchmark starts its own server. If the server above is running, stop it with `Ctrl+C` first.

```bash
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec off
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec on
python3 -m runner overview --current
```

- The API listens at `http://127.0.0.1:8000/v1`. Each model uses all eight GPUs. The benchmark stops its container on completion.
- Use `python3 -m runner list` to find the model key. Benchmark an existing checkpoint after download with `python3 -m runner current bench <key> --spec off`.
- Results for new models go to `models/<key>/bench-results-spec-{off,on}/`. December results for existing checkpoints go to `models/<key>/bench-results-current-spec-off/`.

## Runtime and earlier results

- **December runtime.** TP8, a 16,384-token context limit and up to 32 sequences. Most checkpoints used vLLM 0.34.0. Ergo used the Amazon FMR build. Both Inkling checkpoints used a pinned 0.35 nightly. [Images and dependencies](reports/2026-12-02-environment.json)
- **August benchmarks.** Nine checkpoints released from April through July. Seven supported MTP and ran with it both enabled and disabled. [August throughput and latency](reports/2026-08-b200.md)
- **GPU memory estimates.** Run `python3 -m runner estimate <model-url>` before downloading weights. [HBM estimation guide](guides/hbm-budget-estimation.md)
- **Model compatibility.** Startup errors, verified fixes and test coverage. [Verification summary (Korean)](SUMMARY.md)

## License

The [MIT License](LICENSE) covers the code, documentation and benchmark results. Checkpoint licenses come from their respective publishers. These measurements reflect the author's own work. Consult the publishers' documentation for official specifications.
