English | [한국어](README_ko.md)

# Frontier MoE Serving & Benchmarking

## Why This Asset Exists

For customers evaluating open-weight models, we compared GPU memory requirements, throughput, and response times across serving scenarios for 12 MoE models. Customers can use the results to shortlist models for their workload and reduce trial and error during deployment with serving configurations and fixes tested on eight NVIDIA B200 GPUs.

- Compare model throughput for single requests, chat (8 concurrent requests), high load (32 concurrent requests), document summarization, and code generation. [Benchmark results by scenario](#model-comparison-results)
- Before downloading a model, check its weight size and estimate how many GPUs it needs.
- When choosing a decoding option, compare throughput and time to first token at 1, 8, and 32 concurrent requests (off / MTP / DSpark).
- When deploying a model, look up fixes for known startup issues and use `runner current` to serve, verify, and benchmark it.

[Models](#models) | [Scenarios](#scenarios) | [Throughput](#model-comparison-results) | [Single-request latency](#single-request-latency) | [Getting started](#getting-started)

## Models

| Model and setup | Parameters (total / active per token) | Weights (GiB / files) | Architecture | Release date | Hugging Face |
| --- | --- | ---: | --- | --- | --- |
| [Amazon Ergo](models/ergo-mxfp4/README.md) | 1.1T / 55B | 583.1 / 65 | 64 layers, local attention with global attention every fourth layer | 2026-12-01 | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README.md) | 552B backbone / 8B prefill, 16B decode | 475.3 / 48 | 20-layer causal encoder and 20-layer decoder, compressed KV cache, [196B Engram memory](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) | 2026-10-17 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README.md) | 594B / 17B | 576.8 / 48 | 48-layer decoder with local and global attention, vision encoder | 2026-11-12 | [thinkingmachines/Inkling-2-Small-MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8) |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README.md) | 743B / 39B | 703.7 / 141 | MLA, 78 layers | 2026-06-16 | [zai-org/GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README.md) | 1.6T / 49B | 805.3 / 64 | compressed CSA + HCA | 2026-04-22 | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README.md) | 1.02T / 42B | 962.4 / 34 | hybrid (full + SWA 128) | 2026-04-27 | [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README.md) | 1T / 50B | 970.3 / 175 | hybrid linear + MLA | 2026-05-14 | [inclusionAI/Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T) |
| [Inkling-NVFP4](models/inkling-nvfp4/README.md) | 975B / 41B | 551.3 / 34 | relative + sconv | 2026-07-14 | [thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4) |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README.md) | 550B / 55B | 1,044.1 / 225 | Transformer-Mamba | 2026-06-03 | [nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) |
| [A.X-K2-FP8](models/ax-k2-fp8/README.md) | 688B / 33B | 646.7 / 346 | MLA + sparse (SGA), 61 layers | 2026-07-28 | [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README.md) | 750B / 37B | 700.4 / 39 | standard, 78 layers | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README.md) | 750B / 37B | 490.2 / 53 | standard, 78 layers | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) |

## Scenarios

| Scenario | Input tokens | Output tokens | Concurrency | Requests | What it measures |
|---|---:|---:|---:|---:|---|
| S1 Single request | 200 | 200 | 1 | 30 | Single-request latency |
| S2 Chat | 200 | 200 | 8 | 80 | Throughput for eight concurrent short conversations |
| S3 High load | 200 | 200 | 32 | 160 | Throughput and time to first token at 32 concurrent requests |
| S4 Document summarization | 4,000 | 150 | 8 | 40 | Time to first token for a long prompt and a short answer |
| S5 Code generation | 300 | 1,000 | 8 | 40 | Generation speed and completion time for long answers |

- **Tool:** `vllm bench serve --backend openai-chat`
- **Input:** Random prompts (`--dataset-name random --seed 42`), with target lengths set before applying the chat template
- **Output:** Fixed token count per scenario (`--ignore-eos`)
- **Request count:** Excludes warmup requests for each scenario

## Model comparison results

[![Server-wide output throughput by model and workload, with off, MTP and DSpark side by side](images/throughput/throughput.png)](images/throughput/throughput.pdf)

**Fig. 1.** Output throughput on eight NVIDIA B200 GPUs. Models are ordered by high-load throughput with speculative decoding off.

- All 12 models ran on **8 NVIDIA B200 GPUs** ([benchmark report](reports/2026-12-02-b200.md)).
- Nine models used **vLLM 0.34.0**, the [latest stable release as of 2026-12-02](https://github.com/vllm-project/vllm/releases/tag/v0.34.0).
- **Ergo** used the Amazon build. **Both Inkling models** used vLLM 0.35 nightly ([build versions and images](reports/2026-12-02-environment.json)).
- Each cell lists **off / MTP / DSpark** in that order (`-` means unsupported).[^unsupported]
- Throughput is measured in **tok/s** (server-wide output tokens per second).
- Select an **S1 value** to see the results for that configuration.

| Model | S1 single request | S2 chat | S3 high load | S4 long input | S5 long output |
|---|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README.md) | [98.0](models/ergo-mxfp4/bench-results-spec-off/) / - / [201.4](models/ergo-mxfp4/bench-results-spec-on/) | 647.4 / - / 1,023.7 | 1,858.7 / - / 2,482.3 | 523.8 / - / 741.7 | 665.7 / - / 1,280.0 |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README.md) | [254.5](models/deepseek-v4.1-flash-1017/bench-results-spec-off/) / - / [404.8](models/deepseek-v4.1-flash-1017/bench-results-spec-on/) | 1,461.0 / - / 1,936.0 | 3,818.3 / - / 4,158.1 | 1,100.1 / - / 1,372.8 | 1,485.7 / - / 2,294.0 |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README.md) | [271.3](models/inkling-2-small-mxfp8/bench-results-spec-off/) / - / [359.6](models/inkling-2-small-mxfp8/bench-results-spec-on/) | 1,437.1 / - / 1,398.6 | 3,587.3 / - / 3,254.5 | 1,110.8 / - / 1,122.2 | 1,500.0 / - / 1,691.9 |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README.md) | [129.1](models/glm-5.2-fp8/bench-results-current-spec-off/) / [270.4](models/glm-5.2-fp8/bench-results-current-mtp/) / [219.5](models/glm-5.2-fp8/bench-results-current-dspark/) | 709.2 / 962.8 / 809.3 | 1,900.5 / 2,311.2 / 1,922.2 | 477.6 / 561.8 / 507.5 | 747.9 / 1,109.7 / 917.6 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README.md) | [91.2](models/deepseek-v4-pro-fp8/bench-results-current-spec-off/) / [156.9](models/deepseek-v4-pro-fp8/bench-results-current-mtp/) / [167.4](models/deepseek-v4-pro-fp8/bench-results-current-dspark/) | 630.9 / 920.4 / 696.0 | 1,941.5 / 2,581.6 / 1,238.6 | 454.6 / 480.7 / 511.3 | 638.3 / 991.7 / 982.4 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README.md) | [151.2](models/mimo-2.5-pro-fp8/bench-results-current-spec-off/) / [200.2](models/mimo-2.5-pro-fp8/bench-results-current-mtp/) / - | 764.5 / 952.4 / - | 1,980.1 / 2,236.7 / - | 494.1 / 578.8 / - | 796.3 / 1,054.5 / - |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README.md) | [83.7](models/ring-2.6-1t-fp8/bench-results-current-spec-off/) / [72.3](models/ring-2.6-1t-fp8/bench-results-current-mtp/) / - | 414.0 / 279.0 / - | 790.8 / 690.0 / - | 272.0 / 207.2 / - | 464.9 / 278.3 / - |
| [Inkling-NVFP4](models/inkling-nvfp4/README.md) | [171.3](models/inkling-nvfp4/bench-results-current-spec-off/) / [233.6](models/inkling-nvfp4/bench-results-current-mtp/) / - | 1,001.3 / 1,284.1 / - | 2,869.4 / 3,475.3 / - | 702.7 / 800.8 / - | 998.2 / 1,370.2 / - |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README.md) | [173.0](models/nemotron-3-ultra-bf16/bench-results-current-spec-off/) / [346.4](models/nemotron-3-ultra-bf16/bench-results-current-mtp/) / - | 848.6 / 1,252.4 / - | 2,081.0 / 3,003.0 / - | 548.8 / 719.8 / - | 976.6 / 2,499.3 / - |
| [A.X-K2-FP8](models/ax-k2-fp8/README.md) | [53.6](models/ax-k2-fp8/bench-results-current-spec-off/) / - / [87.6](models/ax-k2-fp8/bench-results-current-dspark/) | 295.8 / - / 316.9 | 992.2 / - / 576.0 | 164.2 / - / 270.9 | 331.9 / - / 380.2 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README.md) | [84.4](models/k-exaone-2.0-fp8/bench-results-current-spec-off/) / [77.6](models/k-exaone-2.0-fp8/bench-results-current-mtp/) / - | 469.1 / 407.1 / - | 1,305.8 / 1,172.1 / - | 243.0 / 295.4 / - | 501.6 / 392.3 / - |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README.md) | [175.6](models/k-exaone-2.0-nvfp4/bench-results-current-spec-off/) / [240.6](models/k-exaone-2.0-nvfp4/bench-results-current-mtp/) / - | 966.0 / 793.2 / - | 2,699.9 / 1,565.2 / - | 704.1 / 683.7 / - | 1,070.6 / 1,142.3 / - |

[^unsupported]: `-` means unsupported in the listed vLLM environment, including targets with no matching public draft. The DSpark releases for [Inkling-NVFP4](https://huggingface.co/RadixArk/Inkling-DSpark-Preview) and [K-EXAONE 2.0](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-DSpark#vllm) target SGLang.

- DeepSeek-V4-Pro DSpark uses a [separate checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark) with the same backbone and a bundled draft.
- K-EXAONE FP8 S4 with decoding off reached 243.0 tok/s on the first run and 379.4 tok/s on repeat. [Both runs](reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)
- Enabling DSpark for DeepSeek-V4.1-Flash-1017 raised S3 throughput by 8.9% and p95 time to first token from 189.4 ms to 1,345.3 ms. [Latency](reports/2026-12-02-b200.md#지연-시간-ms)
- MTP runs include fixes for [Ring linear attention](models/ring-2.6-1t-fp8/README.md) and [BF16 draft loading in Inkling-NVFP4](models/inkling-nvfp4/README.md).
- MTP draft tokens accepted/proposed: Ring-2.6-1T-FP8 37/117,352, K-EXAONE-2.0-FP8 2/117,354.

## Single-request latency

- 30 requests per model and decoding setting after warmup, one request at a time.
- Input target of 200 tokens (208 to 451 after chat formatting, depending on the model). Output fixed at 200 tokens.
- **TTFT** measures time to first token. **ITL** measures gaps between successive streamed chunks, which can contain multiple tokens. **E2EL** measures time from request start to response completion.
- TTFT and E2EL percentiles use one observation per request. ITL percentiles pool all chunk intervals across the 30 requests.

**off** | [MTP](images/latency/mtp.md) | [DSpark](images/latency/dspark.md)

[![P50, P95 and P99 single-request TTFT, ITL and E2EL with speculative decoding off](images/latency/off.png)](images/latency/latency.pdf)

**Fig. 2.** Single-request latency in milliseconds. Models are ordered by median E2EL with speculative decoding off. Each metric keeps the same scale across decoding settings.

Table values are **off / MTP / DSpark**, in milliseconds. Lower is faster. `-` means unsupported.[^unsupported]

<!-- latency tables -->

### Time to first token (TTFT)

| Model | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | [52.2](models/ergo-mxfp4/bench-results-spec-off/s1-single.json) / - / [46.0](models/ergo-mxfp4/bench-results-spec-on/s1-single.json) | 58.5 / - / 48.7 | 59.6 / - / 55.4 |
| DeepSeek-V4.1-Flash-1017 | [22.1](models/deepseek-v4.1-flash-1017/bench-results-spec-off/s1-single.json) / - / [23.5](models/deepseek-v4.1-flash-1017/bench-results-spec-on/s1-single.json) | 24.7 / - / 24.4 | 25.7 / - / 25.7 |
| Inkling-2-Small-MXFP8 | [32.4](models/inkling-2-small-mxfp8/bench-results-spec-off/s1-single.json) / - / [39.5](models/inkling-2-small-mxfp8/bench-results-spec-on/s1-single.json) | 34.0 / - / 41.0 | 35.5 / - / 41.2 |
| GLM-5.2-FP8 | [32.6](models/glm-5.2-fp8/bench-results-current-spec-off/s1-single.json) / [38.3](models/glm-5.2-fp8/bench-results-current-mtp/s1-single.json) / [38.4](models/glm-5.2-fp8/bench-results-current-dspark/s1-single.json) | 33.6 / 41.2 / 39.2 | 50.0 / 57.5 / 45.7 |
| DeepSeek-V4-Pro-FP8 | [37.6](models/deepseek-v4-pro-fp8/bench-results-current-spec-off/s1-single.json) / [45.2](models/deepseek-v4-pro-fp8/bench-results-current-mtp/s1-single.json) / [38.5](models/deepseek-v4-pro-fp8/bench-results-current-dspark/s1-single.json) | 43.1 / 46.2 / 46.7 | 49.6 / 56.7 / 46.8 |
| MiMo-V2.5-Pro-FP8 | [52.4](models/mimo-2.5-pro-fp8/bench-results-current-spec-off/s1-single.json) / [57.2](models/mimo-2.5-pro-fp8/bench-results-current-mtp/s1-single.json) / - | 54.9 / 59.1 / - | 57.8 / 59.4 / - |
| Ring-2.6-1T-FP8 | [204.4](models/ring-2.6-1t-fp8/bench-results-current-spec-off/s1-single.json) / [210.8](models/ring-2.6-1t-fp8/bench-results-current-mtp/s1-single.json) / - | 225.0 / 221.9 / - | 229.2 / 236.4 / - |
| Inkling-NVFP4 | [30.9](models/inkling-nvfp4/bench-results-current-spec-off/s1-single.json) / [32.8](models/inkling-nvfp4/bench-results-current-mtp/s1-single.json) / - | 32.8 / 35.1 / - | 34.1 / 35.1 / - |
| Nemotron-3-Ultra-BF16 | [34.8](models/nemotron-3-ultra-bf16/bench-results-current-spec-off/s1-single.json) / [41.6](models/nemotron-3-ultra-bf16/bench-results-current-mtp/s1-single.json) / - | 35.7 / 42.5 / - | 38.3 / 43.0 / - |
| A.X-K2-FP8 | [252.0](models/ax-k2-fp8/bench-results-current-spec-off/s1-single.json) / - / [260.9](models/ax-k2-fp8/bench-results-current-dspark/s1-single.json) | 256.7 / - / 263.9 | 260.9 / - / 269.2 |
| K-EXAONE-2.0-FP8 | [188.8](models/k-exaone-2.0-fp8/bench-results-current-spec-off/s1-single.json) / [189.5](models/k-exaone-2.0-fp8/bench-results-current-mtp/s1-single.json) / - | 198.2 / 204.7 / - | 199.3 / 217.0 / - |
| K-EXAONE-2.0-NVFP4 | [119.0](models/k-exaone-2.0-nvfp4/bench-results-current-spec-off/s1-single.json) / [115.5](models/k-exaone-2.0-nvfp4/bench-results-current-mtp/s1-single.json) / - | 129.2 / 118.9 / - | 135.2 / 121.3 / - |

### Inter-token latency (ITL)

| Model | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | 9.97 / - / 12.47 | 10.05 / - / 12.74 | 10.11 / - / 12.87 |
| DeepSeek-V4.1-Flash-1017 | 3.83 / - / 5.09 | 3.88 / - / 5.99 | 7.68 / - / 7.67 |
| Inkling-2-Small-MXFP8 | 3.57 / - / 5.72 | 3.67 / - / 5.93 | 7.16 / - / 6.11 |
| GLM-5.2-FP8 | 7.62 / 10.26 / 10.09 | 7.73 / 10.52 / 10.61 | 15.26 / 10.68 / 10.90 |
| DeepSeek-V4-Pro-FP8 | 10.72 / 12.46 / 13.37 | 11.20 / 12.60 / 13.55 | 21.80 / 13.13 / 15.00 |
| MiMo-V2.5-Pro-FP8 | 6.41 / 8.09 / - | 6.46 / 8.15 / - | 12.78 / 8.64 / - |
| Ring-2.6-1T-FP8 | 11.13 / 13.04 / - | 11.20 / 13.11 / - | 33.40 / 39.15 / - |
| Inkling-NVFP4 | 5.74 / 6.62 / - | 5.92 / 6.81 / - | 5.96 / 6.90 / - |
| Nemotron-3-Ultra-BF16 | 5.62 / 9.13 / - | 11.23 / 9.52 / - | 11.27 / 9.99 / - |
| A.X-K2-FP8 | 17.48 / - / 21.56 | 17.55 / - / 21.88 | 18.03 / - / 22.24 |
| K-EXAONE-2.0-FP8 | 10.94 / 11.96 / - | 11.04 / 12.06 / - | 13.07 / 16.76 / - |
| K-EXAONE-2.0-NVFP4 | 5.10 / 5.52 / - | 5.20 / 5.66 / - | 7.68 / 10.78 / - |

### End-to-end latency (E2EL)

| Model | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | 2,037.7 / - / 969.9 | 2,043.5 / - / 1,283.3 | 2,053.9 / - / 1,382.9 |
| DeepSeek-V4.1-Flash-1017 | 785.4 / - / 479.4 | 789.3 / - / 586.5 | 793.9 / - / 637.1 |
| Inkling-2-Small-MXFP8 | 736.6 / - / 532.3 | 740.2 / - / 726.4 | 743.3 / - / 763.5 |
| GLM-5.2-FP8 | 1,547.1 / 748.4 / 865.0 | 1,558.9 / 945.2 / 1,211.5 | 1,570.0 / 1,024.4 / 1,315.3 |
| DeepSeek-V4-Pro-FP8 | 2,192.0 / 1,283.1 / 1,228.9 | 2,199.6 / 1,343.2 / 1,421.9 | 2,206.4 / 1,351.1 / 1,458.3 |
| MiMo-V2.5-Pro-FP8 | 1,321.8 / 995.5 / - | 1,324.4 / 1,059.6 / - | 1,328.3 / 1,120.0 / - |
| Ring-2.6-1T-FP8 | 2,386.0 / 2,767.2 / - | 2,406.3 / 2,783.0 / - | 2,411.3 / 2,795.3 / - |
| Inkling-NVFP4 | 1,166.8 / 855.3 / - | 1,170.8 / 921.4 / - | 1,174.6 / 933.0 / - |
| Nemotron-3-Ultra-BF16 | 1,154.2 / 575.5 / - | 1,157.1 / 643.0 / - | 1,173.4 / 727.5 / - |
| A.X-K2-FP8 | 3,732.4 / - / 2,203.9 | 3,737.9 / - / 2,687.1 | 3,741.6 / - / 3,082.5 |
| K-EXAONE-2.0-FP8 | 2,370.7 / 2,574.0 / - | 2,380.2 / 2,593.1 / - | 2,380.9 / 2,605.5 / - |
| K-EXAONE-2.0-NVFP4 | 1,137.0 / 837.6 / - | 1,151.4 / 895.6 / - | 1,156.3 / 908.1 / - |

<!-- end latency tables -->

## Getting started

### Requirements

- 8 NVIDIA B200 GPUs
- Linux (amd64)
- Docker and NVIDIA Container Toolkit

Run the commands below from the repository root.

### Download weights

Choose the checkpoints you need. Weights default to `/opt/dlami/nvme/models`.

```bash
bash scripts/download.sh  # Defaults to GLM-5.2-FP8
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
bash scripts/download-queue.sh XiaomiMiMo/MiMo-V2.5-Pro inclusionAI/Ring-2.6-1T  # Download multiple checkpoints sequentially
```

### Serve and verify

`runner current` selects the Docker image for each of the 12 models.

```bash
python3 -m runner list
python3 -m runner current verify glm-5.2-fp8
python3 -m runner current serve glm-5.2-fp8
```

Replace `glm-5.2-fp8` with any model key. The API listens at `http://127.0.0.1:8000/v1`. Stop `serve` with `Ctrl+C` before benchmarking.

### Benchmark

```bash
python3 -m runner current bench glm-5.2-fp8               # Speculative decoding off
python3 -m runner current bench glm-5.2-fp8 --use-mtp     # Built-in MTP
python3 -m runner current bench glm-5.2-fp8 --use-dspark  # External DSpark draft
python3 -m runner overview --current                     # Compare December results
```

- **Speculative decoding options** (`serve`, `verify`, `bench`)
  - Off by default
  - To enable, pass either `--use-mtp` or `--use-dspark`
- **DSpark downloads:** Ergo, GLM-5.2 and A.X-K2 use `Amazon-FMR/Ergo-dspark`, `RedHatAI/GLM-5.2-speculator.dspark` and `skt/A.X-K2-DSpark`, respectively. DeepSeek-V4-Pro uses `deepseek-ai/DeepSeek-V4-Pro-DSpark`. Example: `MODEL_ID=RedHatAI/GLM-5.2-speculator.dspark bash scripts/download.sh`.
- **Results:** New MTP and DSpark runs for the nine earlier models write to `models/<key>/bench-results-current-{mtp,dspark}/`. The three new models’ original DSpark runs are in `bench-results-spec-on/`.

### Check GPU memory before downloading

```bash
python3 -m runner estimate https://huggingface.co/skt/A.X-K2
python3 -m runner estimate  # Interactive model selection
```

- `min` = fewest GPUs needed to load the weights
- `free` = total GPU memory left in GiB, using the lower count when `min` is a range
- `AWS EC2 instance` = smallest listed single EC2 instance with enough GPUs, using the upper count when `min` is a range

[Estimation method](guides/hbm-budget-estimation.md)

![runner estimate showing GPU count, free memory and EC2 instance sizes for A.X-K2 and DeepSeek-V4-Flash](images/estimate.png)

## Runtime and guides

- **Benchmark defaults** (8-way tensor parallelism, 16,384-token context limit, up to 32 concurrent sequences) [Images and dependencies](reports/2026-12-02-environment.json)
- [Troubleshoot Docker startup and benchmark results (Korean)](troubleshooting/README.md)
- [August 10, 2026 benchmark report](reports/2026-08-10-b200.md)

## License

The [MIT License](LICENSE) covers the code, documentation and benchmark results. Checkpoint licenses come from their respective publishers. These measurements reflect the author's own work. Consult the publishers' documentation for official specifications.
