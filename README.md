[**English**](README.md) | [Korean](README_ko.md)

# Frontier MoE Serving & Benchmarking

> [!NOTE]
> This repository covers nine frontier MoE checkpoints released from April through July 2026.

This repository contains serving configurations and benchmark results for MoE models of 490 GiB
or larger on a single node with eight B200 GPUs (AWS `p6-b200.48xlarge`). Each model was started,
validated for correctness, and benchmarked across five scenarios under equivalent uv and Docker
configurations (A.X-K2 supports uv only). Every checkpoint ran with TP8; DeepSeek-V4-Pro also used EP.

## Why This Repository Exists

The information required to deploy frontier MoE models on one node is scattered across recipes,
model cards, and issue threads.

- **Single-request numbers in vLLM recipes do not predict multi-user performance.**
  Claims such as "tps up to 70+ for single request" can change sharply under concurrency. In these
  experiments, all seven models with MTP support lost throughput at concurrency 32.
- **Parameter counts alone do not predict memory use.** Mixed precision makes bytes per parameter
  range from 0.54 (V4-Pro, FP4 experts) to 2.04 (Nemotron, BF16). The measured memory difference
  between 1.6T DeepSeek-V4-Pro and 743B GLM-5.2 is only 14%.
- **Model-card defaults are not optimal for every environment.** Model cards often cover several
  checkpoints and hardware targets, so the exact checkpoint and GPU combination still need direct
  measurement.
- **Nemotron-3-Ultra is the only model officially verified on B200.** It is the only vLLM recipe
  whose YAML declares `hardware: b200: verified`. The other recipes target H200, B300, MI355X, or
  GB200, making B200 an unlisted configuration that merely satisfies the stated requirements.

The repository measures all nine checkpoints on the same hardware and scenarios, records the
rationale behind each configuration, and documents issues found during execution. The `runner`
package automates startup, validation, and benchmarking so each workflow is reproducible with one
command.

## Getting Started

```bash
bash scripts/download.sh                                # Defaults to GLM-5.2-FP8; override MODEL_ID
bash scripts/download-queue.sh <model-id> ...           # Sequential download (~6.7 TiB for all nine)
cd models/<MODEL>/uv && bash setup.sh && bash serve.sh  # Option 1: uv
bash models/<MODEL>/docker/serve.sh                     # Option 2: Docker (AWS DLC; excludes A.X-K2)
python3 -m runner verify <MODEL>                        # Startup + correctness + tool calling
python3 -m runner bench <MODEL> --spec on               # Startup + warmup + benchmark + summary
python3 -m runner overview                              # Cross-model summary
```

The CLI also provides `list`, `preflight`, `summary`, `compare`, and `run-all`. The uv and Docker
paths produced the same KV-cache capacity and correct answers. A.X-K2 is uv-only because its model
support must be backported into vLLM.

### Before Downloading: Check Whether the Model Fits

Discovering an HBM shortage after downloading 1.5 TB of weights wastes both time and bandwidth.
Pass a Hugging Face URL or repository ID to estimate the required GPU count and remaining memory
across seven GPU types.

```bash
python3 -m runner estimate https://huggingface.co/skt/A.X-K2   # Accepts a URL or repository ID
python3 -m runner estimate                                     # Interactive when no argument is given
```

![runner estimate output](images/estimate.png)

The first result in the screenshot uses the A.X-K2 URL directly; the second uses interactive mode.
`min` is the minimum number of GPUs required for the weights, and `free` is the memory left at that
count. `AWS EC2 instance` is the smallest listed single-instance size that covers the conservative
end of `min`; for example, 2xRTX PRO 6000 maps to `g7e.12xlarge`. `*` marks specification-based
estimates; only B200 and RTX 6000 Pro have measured calibration data.

Across ten measurements (nine models on 8xB200 and one on 2xRTX 6000 Pro), the estimator reproduced
KV-token capacity within 0.29%. It omits KV estimates for architectures without enough evidence.
See [hbm-budget-estimation.md](guides/hbm-budget-estimation.md) for the methodology and limitations.

## Benchmark Results

### Models

| Model | Size (total-active) | Weights (measured) | Attention | Release date | Hugging Face |
|---|---|---|---|---|---|
| [GLM-5.2-FP8](models/glm-5.2-fp8/) | 743B-A39B | 703.7 GiB (141 shards) | MLA, 78 layers | 2026-06-16 | [zai-org/GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/) | 1.6T-A49B | 805.3 GiB (64 shards) | compressed CSA + HCA | 2026-04-22 | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/) | 1.02T-A42B | 962.4 GiB (34 shards) | hybrid (full + SWA 128) | 2026-04-27 | [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/) | 1T-A50B | 970.3 GiB (175 shards) | hybrid linear + MLA | 2026-05-14 | [inclusionAI/Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T) |
| [Inkling-NVFP4](models/inkling-nvfp4/) | 975B-A41B | 551.3 GiB (34 shards) | relative + sconv | 2026-07-14 | [thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4) |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/) | 550B-A55B | 1044.1 GiB (225 shards) | Transformer-Mamba | 2026-06-03 | [nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) |
| [A.X-K2-FP8](models/ax-k2-fp8/) | 688B-A33B | 646.7 GiB (346 shards) | MLA + sparse (SGA), 61 layers | 2026-07-28 | [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/) | 750B-A37B | 700.4 GiB (39 shards) | standard, 78 layers | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/) | 750B-A37B | 490.2 GiB (53 shards) | standard, 78 layers | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) |

Precision suffixes in model names are this repository's directory convention. Some Hugging Face
repositories omit the precision from their names; for example, `deepseek-ai/DeepSeek-V4-Pro` is the
FP8 checkpoint. The actual precision was verified from each checkpoint configuration and is also
available through `python3 -m runner list`.

### Scenarios

The suite combines three common usage patterns (short chat, document summarization, and code
generation) with two concurrency stress levels. All nine models were measured under the same
conditions.

| Scenario | Input tokens | Output tokens | Concurrency | Requests | Purpose |
|---|---:|---:|---:|---:|---|
| S1. Single user | 200 | 200 | 1 | 30 | Unqueued latency baseline |
| S2. Chat | 200 | 200 | 8 | 80 | Typical chatbot traffic |
| S3. High load | 200 | 200 | 32 | 160 | Saturates `max-num-seqs 32` |
| S4. Summarization | 4,000 | 150 | 8 | 40 | Long input (RAG and document summaries) |
| S5. Code generation | 300 | 1,000 | 8 | 40 | Long output (code and long-form writing) |

The benchmark tool is vLLM's built-in `vllm bench serve` with `--dataset-name random`,
`--backend openai-chat`, `--ignore-eos`, and `--seed 42`. `--ignore-eos` fixes output length for
cross-scenario comparisons. Each scenario starts with a discarded warmup run.

### Speculative Decoding (MTP)

Every model was measured with MTP enabled and disabled. The tables show those configurations as
`off / on`.

<details>
<summary><b>What MTP is and why both configurations were measured</b></summary>

MTP (Multi-Token Prediction) is speculative decoding built into the model. A conventional LLM
generates one token per step. MTP first predicts several future tokens with a small draft module,
then asks the main model to verify them in one pass. Accepted tokens are retained; tokens from the
first mismatch onward are discarded.

- **Accepted drafts save work.** One forward pass emits multiple tokens, reducing time per output
  token (TPOT).
- **Computation increases regardless of acceptance.** Draft generation and verification add work.
  The impact can be small at low GPU utilization, but a full batch makes draft work compete with
  other requests.
- **Draft counts differ by model.** They range from one to five in this repository. More drafts can
  increase the gain when accepted, but also increase wasted work when rejected.

Measuring only one configuration misses workload-dependent behavior. One model improved by 109% for
a single request but lost 76% at concurrency 32. Since the server's `--speculative-config` flag can
toggle MTP, compare both settings against the production workload.

TPOT and ITL need careful interpretation when MTP is active. With multiple tokens emitted per step,
ITL becomes the interval between steps while TPOT remains time per token. Their ratio (ITL/TPOT) is
the effective number of tokens emitted per step. A value of 1.00 means MTP is not actually working.
Use TPOT for perceived generation speed.

</details>

### Measured Comparison Across Nine Checkpoints

Values are output tok/s in `MTP off / on` format. Ring has no MTP entry and therefore has a single
value. Bold marks the best result for each scenario. Regenerate this table with
`python3 -m runner overview`; per-model `benchmark.md` files include TTFT, TPOT, ITL, and E2EL.

| Model | KV cache | S1 single | S2 chat | S3 load | S4 summary | S5 code |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 1,594,304 | 100 / 208 | 570 / 394 | 1733 / 408 | 267 / 402 | 633 / 930 |
| DeepSeek-V4-Pro-FP8 | 733,682 | 72 / 113 | 441 / 315 | 1193 / 549 | 234 / 277 | 468 / 489 |
| MiMo-V2.5-Pro-FP8 | 7,030,052 | 134 / 160 | 657 / 559 | 1464 / 922 | 298 / 531 | 700 / 873 |
| Ring-2.6-1T-FP8 | 3,609,152 | 72 | 353 | 650 | 239 | 403 |
| Inkling-NVFP4 | 2,102,897 | 135 / 178 | 791 / 614 | **2529** / 1376 | 593 / 560 | 907 / 1100 |
| Nemotron-3-Ultra-BF16 | 6,626,846 | 152 / **258** | 744 / 793 | 1248 / 1083 | 553 / **658** | 940 / **1876** |
| A.X-K2-FP8 | 972,672 | 79 | 423 | 1263 | 300 | 503 |
| K-EXAONE-2.0-FP8 | 5,080,534 | 99 / 88 | 511 / 411 | 1243 / 1097 | 417 / 333 | 587 / 432 |
| K-EXAONE-2.0-NVFP4 | **14,644,519** | 150 / 147 | **824** / 668 | 2075 / 1480 | 613 / 596 | 896 / 960 |

KV-cache capacities use each model's default `max-model-len`, so the contexts are not uniform
(mostly 131072; MiMo uses 1M and Nemotron uses 262144). The two K-EXAONE runs use a different vLLM
version and should not be compared directly with the other seven. A.X-K2 is not supported upstream,
so its support code was backported into vLLM 0.26.0; its vLLM and PyTorch versions match the other six
stable-version models.

### Latency Metrics (ms)

Throughput alone does not describe perceived speed. The following tables use `MTP off / on`; bold
marks the lowest value for each metric and scenario. Metric definitions are available in the
[GLM-5.2 benchmark report](models/glm-5.2-fp8/benchmark.md).

<details>
<summary><b>S1 single user</b> (input 200, output 200, c=1)</summary>

| Model | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 191 / **51** | 197 / **53** | 9.12 / 4.69 | 9.12 / 13.17 | 2008 / 981 |
| DeepSeek-V4-Pro-FP8 | 175 / 185 | 179 / 189 | 13.07 / 8.03 | 13.01 / 14.95 | 2775 / 1778 |
| MiMo-V2.5-Pro-FP8 | 126 / 129 | 137 / 138 | 6.86 / 5.57 | 6.86 / 9.30 | 1491 / 1242 |
| Ring-2.6-1T-FP8 | 298 | 310 | 12.50 | 12.50 | 2787 |
| Inkling-NVFP4 | 205 / 209 | 208 / 219 | 6.42 / 4.54 | 6.41 / 7.26 | 1482 / 1119 |
| Nemotron-3-Ultra-BF16 | 141 / 151 | 145 / 157 | 5.91 / **3.10** | **5.90** / 10.49 | 1316 / **768** |
| A.X-K2-FP8 | 199 | 226 | 11.69 | 11.68 | 2525 |
| K-EXAONE-2.0-FP8 | 177 / 180 | 182 / 184 | 9.24 / 10.51 | 9.22 / 10.48 | 2016 / 2272 |
| K-EXAONE-2.0-NVFP4 | 124 / 128 | 130 / 133 | 6.05 / 6.21 | 6.03 / 9.49 | 1328 / 1364 |

</details>

<details>
<summary><b>S2 chat</b> (input 200, output 200, c=8)</summary>

| Model | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 412 / **127** | 455 / 334 | 12.01 / 9.71 | 12.10 / 20.53 | 2805 / 2126 |
| DeepSeek-V4-Pro-FP8 | 324 / 210 | 472 / 380 | 16.53 / 17.34 | 16.57 / 23.67 | 3616 / 3696 |
| MiMo-V2.5-Pro-FP8 | 230 / 138 | **258** / 2440 | 11.06 / 11.47 | 11.12 / 13.83 | 2431 / 2449 |
| Ring-2.6-1T-FP8 | 833 | 860 | 18.60 | 18.57 | 4538 |
| Inkling-NVFP4 | 400 / 214 | 422 / 439 | **8.16** / 11.61 | **8.20** / 9.46 | 2023 / 2663 |
| Nemotron-3-Ultra-BF16 | 266 / 182 | 290 / 348 | 9.46 / 8.93 | 9.62 / 18.72 | 2147 / 2031 |
| A.X-K2-FP8 | 705 | 858 | 15.31 | 15.32 | 3796 |
| K-EXAONE-2.0-FP8 | 502 / 345 | 542 / 396 | 13.21 / 17.80 | 13.19 / 17.82 | 3131 / 3888 |
| K-EXAONE-2.0-NVFP4 | 235 / 145 | 279 / 402 | 8.55 / 11.18 | 8.56 / 11.06 | **1937** / 2376 |

</details>

<details>
<summary><b>S3 high load</b> (input 200, output 200, c=32)</summary>

| Model | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 410 / 509 | 456 / 8250 | 16.43 / 39.41 | 16.79 / 32.04 | 3691 / 8377 |
| DeepSeek-V4-Pro-FP8 | 580 / 372 | 630 / 650 | 23.99 / 35.31 | 24.04 / 32.71 | 5357 / 7432 |
| MiMo-V2.5-Pro-FP8 | 386 / 365 | 549 / 2888 | 20.00 / 29.63 | 19.64 / 24.78 | 4363 / 6741 |
| Ring-2.6-1T-FP8 | 1821 | 1861 | 40.34 | 40.82 | 9841 |
| Inkling-NVFP4 | 355 / 402 | 388 / 623 | **10.91** / 21.50 | **11.04** / 13.20 | **2525** / 4771 |
| Nemotron-3-Ultra-BF16 | 2693 / 3159 | 2847 / 3541 | 12.17 / 14.05 | 11.84 / 24.70 | 5111 / 5939 |
| A.X-K2-FP8 | 403 | 436 | 23.38 | 23.54 | 5071 |
| K-EXAONE-2.0-FP8 | 348 / 355 | 419 / 418 | 24.05 / 27.46 | 24.17 / 27.57 | 5140 / 5817 |
| K-EXAONE-2.0-NVFP4 | 281 / **254** | **313** / 365 | 14.06 / 20.34 | 14.16 / 16.25 | 3071 / 4295 |

</details>

<details>
<summary><b>S4 document summarization</b> (input 4,000, output 150, c=8)</summary>

| Model | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 928 / 268 | 5428 / 1602 | 16.83 / 16.50 | 12.33 / 20.75 | 3300 / 2842 |
| DeepSeek-V4-Pro-FP8 | 1100 / 467 | 3729 / 2024 | 23.74 / 23.49 | 16.72 / 23.83 | 4644 / 4131 |
| MiMo-V2.5-Pro-FP8 | 634 / 302 | 5307 / 917 | 14.13 / 12.59 | 11.09 / 13.64 | 2649 / 2210 |
| Ring-2.6-1T-FP8 | 1043 | 2054 | 26.44 | 18.71 | 4977 |
| Inkling-NVFP4 | 464 / 274 | 647 / 680 | 10.39 / 11.99 | **8.52** / 9.77 | 2011 / 2082 |
| Nemotron-3-Ultra-BF16 | 785 / 374 | 816 / 844 | **9.31** / 9.37 | 9.49 / 18.34 | 2171 / **1767** |
| A.X-K2-FP8 | 1027 | 1465 | 19.90 | 16.01 | 3994 |
| K-EXAONE-2.0-FP8 | 595 / 471 | 841 / 852 | 15.24 / 20.95 | 13.17 / 17.92 | 2866 / 3594 |
| K-EXAONE-2.0-NVFP4 | 460 / **257** | 646 / **645** | 9.97 / 11.52 | 8.55 / 11.02 | 1949 / 1961 |

</details>

<details>
<summary><b>S5 code generation</b> (input 300, output 1,000, c=8)</summary>

| Model | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---:|---:|---:|---:|---:|
| GLM-5.2-FP8 | 406 / **127** | 461 / 330 | 12.22 / 7.83 | 12.25 / 21.21 | 12635 / 7983 |
| DeepSeek-V4-Pro-FP8 | 330 / 211 | 366 / 383 | 16.77 / 13.72 | 16.78 / 23.76 | 17085 / 14065 |
| MiMo-V2.5-Pro-FP8 | 248 / 139 | 274 / 281 | 11.19 / 8.83 | 11.21 / 14.08 | 11439 / 9014 |
| Ring-2.6-1T-FP8 | 1083 | 1088 | 18.81 | 18.83 | 19859 |
| Inkling-NVFP4 | 398 / 209 | 428 / 434 | 8.43 / 6.97 | **8.45** / 9.69 | 8821 / 7202 |
| Nemotron-3-Ultra-BF16 | 252 / 178 | **271** / 304 | 8.31 / **3.88** | 15.20 / 16.09 | 8550 / **4053** |
| A.X-K2-FP8 | 377 | 417 | 15.53 | 15.50 | 15884 |
| K-EXAONE-2.0-FP8 | 330 / 503 | 382 / 551 | 13.30 / 18.07 | 13.30 / 18.07 | 13628 / 18514 |
| K-EXAONE-2.0-NVFP4 | 244 / 138 | 379 / 391 | 8.67 / 8.11 | 8.65 / 11.18 | 8931 / 8234 |

</details>

Nemotron's S3 TTFT of 2693 ms is caused by `--max-num-seqs 16` (the recipe value; other models use
32), not overload. When the client submits 32 requests, the server admits only 16 and queues the
rest. GLM's S3 MTP-on TTFT p95 spike to 8250 ms is limited to the first wave, but TPOT moves in the
same direction (16.43 to 39.41 ms), confirming that the throughput loss is real. High TTFT tails for
long input (S4) result from chunked prefill combining several requests in the same step, not queueing.

## Key Findings

**Speculative decoding is not always beneficial.** The following table shows throughput changes
after enabling MTP. Models use one to five draft tokens and span MLA, CSA+HCA, sliding-window, and
Mamba attention, yet their behavior converges as concurrency rises.

| Model | Draft | S1 single | S2 chat | S3 load | S4 summary | S5 code | ITL/TPOT | MTP works |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| GLM-5.2-FP8 | 5 | +109.1% | -30.8% | **-76.4%** | +50.7% | +47.0% | 2.81 | Yes |
| DeepSeek-V4-Pro-FP8 | 2 | +57.2% | -28.4% | -54.0% | +18.2% | +4.4% | 1.86 | Yes |
| MiMo-V2.5-Pro-FP8 | 1 | +19.7% | -15.0% | -37.0% | +78.2% | +24.8% | 1.67 | Yes |
| Inkling-NVFP4 | 1 | +32.3% | -22.3% | -45.6% | -5.5% | +21.3% | 1.60 | Yes |
| Nemotron-3-Ultra-BF16 | 5 | +70.1% | **+6.6%** | -13.2% | +18.9% | **+99.7%** | 4.15 | Yes |
| K-EXAONE-2.0-FP8 | 1 | -11.3% | -19.5% | -11.8% | -20.0% | -26.5% | **1.00** | **No** |
| K-EXAONE-2.0-NVFP4 | 1 | -2.1% | -18.9% | -28.7% | -2.7% | +7.2% | 1.53 | Yes |

The outcome depends on the scenario. The next table counts how many of the seven MTP-capable models
improved throughput; Ring is excluded because it has no MTP path.

| Scenario | Models faster with MTP | Interpretation |
|---|---:|---|
| S1 (c=1) | 5 of 7 | Low GPU utilization limits the cost of draft computation |
| S2 (c=8) | 1 of 7 | As the batch fills, drafts compete with other requests |
| S3 (c=32) | **0 of 7** | Every model slowed down, by as much as 76.4% |
| S4 (c=8, input 4000) | 4 of 7 | Prefill dominates, reducing decode contention |
| S5 (c=8, output 1000) | 6 of 7 | More decode steps create more opportunities for MTP |

**All seven models lose throughput at concurrency 32.** Conversely, six improve for long-output S5.
The effect is therefore a balance between batch occupancy and decode length, not simply "high
concurrency is bad." Nemotron is the only model that improves in S2 because its recipe keeps the
batch shallower with `--max-num-seqs 16` instead of 32.

**NVFP4 was faster than FP8 for the same model.** Both K-EXAONE 2.0 precisions were measured with the
same vLLM version, isolating the precision effect. Weights fell 30%, from 700.4 to 490.2 GiB; KV
capacity increased 2.9x; and throughput improved by 47% to 67% across all scenarios, including +51.7%
in S1 and +66.9% in S3. Measured MTP acceptance was 0.0% for FP8 and 38.9-51.8% for NVFP4.

**The ITL/TPOT ratio reveals whether MTP is active.** The ratio is the effective number of tokens per
step. A value of 1.00 means speculative decoding is not functioning. K-EXAONE FP8 is the observed
example, with a measured acceptance rate of 0.0%. This can be detected from benchmark output without
searching server logs.

## Verified Environment

| Item | Value |
|---|---|
| GPU | NVIDIA B200 x 8 (183,359 MiB each = 1432 GiB), full-mesh NVLink NV18 |
| CPU / RAM / disk | 192 cores / 1996 GiB / 27 TB ephemeral NVMe |
| Driver / CUDA | 595.71.05 / CUDA 13.2 (AWS `p6-b200.48xlarge` class) |
| vLLM | 0.26.0 (PyTorch 2.11.0+cu130, Transformers 5.14.1); K-EXAONE uses nightly + PyTorch 2.13; A.X-K2 uses 0.26.0 with the axk2 backport |

## Repository Layout and Documentation

| Path | Contents |
|---|---|
| `runner/` | Measurement automation: registry, startup, benchmarks, summaries, and preflight checks |
| `scripts/` | Shared downloaders and uv environment setup |
| `models/<MODEL>/` | Per-model `README.md`, uv and Docker startup paths, and `benchmark.md` analysis |
| `guides/` | Pre-deployment guidance, including HBM budgeting before downloads |
| `troubleshooting/` | Issues and fixes found during execution: 12 uv environment problems, benchmark integrity, and the A.X-K2 backport |

Detailed reports: [GLM-5.2](models/glm-5.2-fp8/benchmark.md),
[V4-Pro](models/deepseek-v4-pro-fp8/benchmark.md),
[MiMo](models/mimo-2.5-pro-fp8/benchmark.md),
[Ring](models/ring-2.6-1t-fp8/benchmark.md),
[Inkling](models/inkling-nvfp4/benchmark.md),
[Nemotron](models/nemotron-3-ultra-bf16/benchmark.md),
[A.X-K2](models/ax-k2-fp8/benchmark.md),
[K-EXAONE FP8](models/k-exaone-2.0-fp8/benchmark.md), and
[K-EXAONE NVFP4](models/k-exaone-2.0-nvfp4/benchmark.md).

Start with [hbm-budget-estimation.md](guides/hbm-budget-estimation.md). Configuration rationale and
fixes are documented in [uv-native-setup-b200.md](troubleshooting/uv-native-setup-b200.md),
[benchmark-integrity.md](troubleshooting/benchmark-integrity.md),
[axk2-vllm-backport.md](troubleshooting/axk2-vllm-backport.md), and [SUMMARY.md](SUMMARY.md).

## Limitations

- Throughput from some initial measurement sets could not be reproduced. The cause remains unknown;
  JIT compilation, queue overlap, and missing warmup were ruled out. Median TPOT and ITL remained
  consistent in those runs.
- NVFP4 output quality was not evaluated. Only speed and memory gains were measured, so production
  use requires a separate quality evaluation.
- KV-cache measurements use each model's default `max-model-len`, so context lengths are not uniform.
- The 1M-context case, DP + EP configurations, and the Nemotron NVFP4 variant were not measured.
- Kimi-K3 was excluded because it does not fit on 8xB200. Its source checkpoint already uses MXFP4
  (4-bit), so the NVFP4 conversion is actually 79 GiB larger. See
  [hbm-budget-estimation.md](guides/hbm-budget-estimation.md) for the calculation.
- A.X-K2 lacks upstream vLLM support, so the relevant code from SKT's fork was backported into 0.26.0.
  Sparse-backend activation, correctness, and tool calling were validated, but this is not an
  official configuration. Docker is also unavailable because the backport cannot be applied to the
  image. See [axk2-vllm-backport.md](troubleshooting/axk2-vllm-backport.md) for details.

## License

MIT. The license applies to benchmark results, documentation, and the `runner` code. Model
checkpoints remain subject to their distributors' licenses; review each model card before use.

## Disclaimer

This repository reflects the author's personal views and measured experience. It does not represent
official documentation or the position of the author's employer. Official documentation takes
precedence if it differs from this repository.

Results were measured at a specific time in the environment listed above. Changes to vLLM, drivers,
or checkpoints may change the results. Rebenchmark in the target environment before making an
adoption decision.
