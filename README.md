English | [한국어](README_ko.md)

# Frontier MoE Serving & Benchmarking

## Why This Asset Exists

For customers evaluating open-weight models, we compared GPU memory requirements, throughput, and response times across serving scenarios for 12 MoE models. Customers can use the results to shortlist models for their workload and reduce trial and error during deployment with serving configurations and fixes tested on eight NVIDIA B200 GPUs.

- Compare model throughput for single requests, chat (8 concurrent requests), high load (32 concurrent requests), document summarization, and code generation. [Benchmark results by scenario](#model-comparison-results)
- Before downloading a model, check its weight size and estimate how many GPUs it needs.
- When choosing a decoding option, compare throughput and time to first token at 1, 8, and 32 concurrent requests (off / MTP / DSpark).
- When deploying a model, look up fixes for known startup issues and use `runner current` to serve, verify, and benchmark it.

[Models](#models) | [Scenarios](#scenarios) | [Model comparison results](#model-comparison-results) | [Getting started](#getting-started)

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
