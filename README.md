English | [한국어](README_ko.md)

# Frontier MoE Serving & Benchmarking

We served 12 MoE checkpoints with vLLM on a single node with eight NVIDIA B200 GPUs. On December 2, 2026, **all 5,250 measured requests succeeded**, generating **1.5 million output tokens**. All 12 checkpoints passed arithmetic, reasoning output and tool-call checks. [Five-scenario benchmark report (Korean)](reports/2026-12-02-b200.md)

## December results for all 12 models

The table shows aggregate output tokens per second (tok/s) with speculative decoding off.

- **S1, S2 and S3** use 200 input and 200 output tokens with 1, 8 and 32 concurrent requests, respectively.
- **S4 and S5** use 8 concurrent requests. S4 uses 4,000 input and 150 output tokens. S5 uses 300 input and 1,000 output tokens.

| Model | S1 single | S2 chat | S3 high load | S4 long input | S5 long output |
|---|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README.md) | 98.0 | 647.4 | 1,858.7 | 523.8 | 665.7 |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README.md) | 254.5 | 1,461.0 | 3,818.3 | 1,100.1 | 1,485.7 |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README.md) | 271.3 | 1,437.1 | 3,587.3 | 1,110.8 | 1,500.0 |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README.md) | 129.1 | 709.2 | 1,900.5 | 477.6 | 747.9 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README.md) | 91.2 | 630.9 | 1,941.5 | 454.6 | 638.3 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README.md) | 151.2 | 764.5 | 1,980.1 | 494.1 | 796.3 |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README.md) | 83.7 | 414.0 | 790.8 | 272.0 | 464.9 |
| [Inkling-NVFP4](models/inkling-nvfp4/README.md) | 171.3 | 1,001.3 | 2,869.4 | 702.7 | 998.2 |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README.md) | 173.0 | 848.6 | 2,081.0 | 548.8 | 976.6 |
| [A.X-K2-FP8](models/ax-k2-fp8/README.md) | 53.6 | 295.8 | 992.2 | 164.2 | 331.9 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README.md) | 84.4 | 469.1 | 1,305.8 | 243.0 | 501.6 |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README.md) | 175.6 | 966.0 | 2,699.9 | 704.1 | 1,070.6 |

K-EXAONE-2.0-FP8 delivered 243.0 tok/s in S4 on the first run and 379.4 tok/s in a repeat after restarting the server. [Both measurements](reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)

### Three new models with DSpark enabled

DSpark drafts tokens for the model to verify together. The last column shows the throughput change at 32 concurrent requests relative to the same model with DSpark off.

| Model | S1 single | S2 chat | S3 high load | S4 long input | S5 long output | S3 change |
|---|---:|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README.md) | 201.4 | 1,023.7 | 2,482.3 | 741.7 | 1,280.0 | +33.6% |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README.md) | 404.8 | 1,936.0 | 4,158.1 | 1,372.8 | 2,294.0 | +8.9% |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README.md) | 359.6 | 1,398.6 | 3,254.5 | 1,122.2 | 1,691.9 | -9.3% |

At 32 concurrent requests, enabling DSpark increased DeepSeek throughput by 8.9% and raised p95 time to first token from 189.4 ms to 1,345.3 ms.

## August results for the nine existing models

Each cell shows output tok/s with MTP off / on, rounded to the nearest whole token per second. Ring and A.X-K2 ran with MTP off only. The August and December runs used different vLLM builds and context limits. [August settings and latency](reports/2026-08-b200.md)

| Model | S1 single | S2 chat | S3 high load | S4 long input | S5 long output |
|---|---:|---:|---:|---:|---:|
| [GLM-5.2-FP8](models/glm-5.2-fp8/benchmark.md) | 100 / 208 | 570 / 394 | 1,733 / 408 | 267 / 402 | 633 / 930 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/benchmark.md) | 72 / 113 | 441 / 315 | 1,193 / 549 | 234 / 277 | 468 / 489 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/benchmark.md) | 134 / 160 | 657 / 559 | 1,464 / 922 | 298 / 531 | 700 / 873 |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/benchmark.md) | 72 | 353 | 650 | 239 | 403 |
| [Inkling-NVFP4](models/inkling-nvfp4/benchmark.md) | 135 / 178 | 791 / 614 | 2,529 / 1,376 | 593 / 560 | 907 / 1,100 |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/benchmark.md) | 152 / 258 | 744 / 793 | 1,248 / 1,083 | 553 / 658 | 940 / 1,876 |
| [A.X-K2-FP8](models/ax-k2-fp8/benchmark.md) | 79 | 423 | 1,263 | 300 | 503 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/benchmark.md) | 99 / 88 | 511 / 411 | 1,243 / 1,097 | 417 / 333 | 587 / 432 |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/benchmark.md) | 150 / 147 | 824 / 668 | 2,075 / 1,480 | 613 / 596 | 896 / 960 |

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

## Runtime and guides

- **December runtime.** TP8, a 16,384-token context limit and up to 32 sequences. Most checkpoints used vLLM 0.34.0. Ergo used the Amazon FMR build. Both Inkling checkpoints used a pinned 0.35 nightly. [Images and dependencies](reports/2026-12-02-environment.json)
- **GPU memory estimates.** Run `python3 -m runner estimate <model-url>` before downloading weights. [HBM estimation guide](guides/hbm-budget-estimation.md)
- **Model compatibility.** Startup errors, verified fixes and test coverage. [Verification summary (Korean)](SUMMARY.md)

## License

The [MIT License](LICENSE) covers the code, documentation and benchmark results. Checkpoint licenses come from their respective publishers. These measurements reflect the author's own work. Consult the publishers' documentation for official specifications.
