# Frontier MoE Serving & Benchmarking

> [!NOTE]
> 2026년 4~7월에 공개된 frontier MoE 체크포인트 9개를 대상으로 합니다.

B200 8장 단일 노드(AWS `p6-b200.48xlarge`)에서 490 GiB 이상 MoE 모델을 vLLM으로 서빙하고
벤치마크한 실측 기록입니다. 모델별로 기동, 정답 검증, 5개 시나리오 벤치마크를 uv와 Docker 양쪽에서
같은 조건으로 수행했습니다(A.X-K2만 uv 전용). 전부 TP8이 필수인 크기이고 DeepSeek-V4-Pro만
EP를 함께 씁니다.

## Why this repo?

frontier MoE 모델을 단일 노드에 올릴 때 정작 필요한 정보가 흩어져 있거나 없습니다.

- **vLLM 레시피는 단일 요청 기준으로만 성능을 말합니다.** "tps up to 70+ for single request" 같은
  문구는 다중 사용자 서빙에서 그대로 재현되지 않습니다. 실제로 측정한 7개 모델 전부 concurrency 32에서
  추측 디코딩이 손해였습니다.
- **모델 카드의 파라미터 수로는 메모리를 예측할 수 없습니다.** 정밀도 혼합 때문에 bytes/param이 0.54(V4-Pro,
  FP4 expert)에서 2.04(Nemotron, BF16)까지 갈립니다. 1.6T DeepSeek-V4-Pro와 743B GLM-5.2의 실제 메모리 차이는 14%뿐입니다.
- **모델 카드의 권장 설정이 내 환경에서 최적이라는 보장은 없습니다.** 카드는 보통 여러 변형과 여러
  하드웨어를 함께 다루므로, 실제로 쓸 체크포인트와 GPU 조합에서 직접 재보는 편이 안전합니다.
- **B200에서 공식 검증된 모델은 Nemotron-3-Ultra 하나뿐입니다.** vLLM 레시피 YAML에
  `hardware: b200: verified`가 있는 것이 이 모델뿐이고, 나머지는 H200이나 B300, MI355X, GB200
  기준이라 B200은 "요구사항은 충족하지만 목록에 없는" 구성이었습니다.

그래서 9개 체크포인트를 같은 하드웨어, 같은 시나리오로 재현 가능하게 측정하고 구성 근거와 부딪힌 문제를
함께 남겼습니다. 측정은 `runner` 패키지로 자동화해 명령 한 줄로 재현됩니다.

## Getting Started

```bash
bash scripts/download.sh                                # 기본값 GLM-5.2-FP8, MODEL_ID로 변경
bash scripts/download-queue.sh <model-id> ...           # 순차 다운로드 (9개 전체 약 6.7 TiB)
cd models/<MODEL>/uv && bash setup.sh && bash serve.sh  # Option 1: uv
bash models/<MODEL>/docker/serve.sh                     # Option 2: Docker (AWS DLC, A.X-K2 제외)
python3 -m runner verify <MODEL>                        # 기동 + 정답 + tool calling
python3 -m runner bench <MODEL> --spec on               # 기동 + 워밍업 + 측정 + 요약
python3 -m runner overview                              # 9개 모델 종합표
```

`list`, `preflight`, `summary`, `compare`, `run-all`도 있고, 두 기동 경로가 같은 KV 캐시 크기와
정답을 냈습니다. A.X-K2는 vLLM에 모델 지원을 이식해야 해서 uv 경로만 있습니다.

### 다운로드 전에: 들어갈지 먼저 확인

가중치를 1.5 TB 내려받은 뒤에 "안 들어간다"를 알면 시간과 대역폭이 날아갑니다.
HuggingFace 주소만 넣으면 GPU 6종에 대해 필요한 장수와 남는 메모리를 알려줍니다.

```bash
python3 -m runner estimate https://huggingface.co/skt/A.X-K2   # URL, repo id 둘 다 됩니다
python3 -m runner estimate                                     # 인수 없으면 대화형
```

```
skt/A.X-K2
weights  646.7 GiB  [lookup]  346 shards, F8_E4M3 689.2B, BF16 2.5B, F32 0.0B

GPU                       per GPU    min     free       KV @8  concurrent  verdict     
---------------------------------------------------------------------------------------
RTX 6000 Pro Blackwell *     95.2     >8      -31           -           -  NO          
A100 80GB *                  79.7     >8     -143           -           -  NO          
H100 80GB *                  79.3     >8     -145           -           -  NO          
H200 141GB *                139.9      6      +56     498,372        3.8x  OK (6 GPU)  
B200                        178.3      5     +112     972,660        7.4x  OK (5 GPU)  
B300 *                      286.9      3     +102   2,312,116       17.6x  OK (3 GPU)
```

실측 10건(B200 8장 9개 + RTX 6000 Pro 2장 1개)에서 KV 토큰 수까지 오차 0.29% 이내로
재현하고, 실측이 없는 아키텍처는 숫자를 지어내지 않습니다. 판정 근거와 한계는
[hbm-budget-estimation.md](guides/hbm-budget-estimation.md)에 있습니다.

## Benchmark Results

### 대상 모델

| 모델 | 크기 (total-active) | weights (실측) | attention | 공개일 | HuggingFace |
|---|---|---|---|---|---|
| [GLM-5.2-FP8](models/glm-5.2-fp8/) | 743B-A39B | 703.7 GiB (141 shards) | MLA 78 layer | 2026-06-16 | [zai-org/GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/) | 1.6T-A49B | 805.3 GiB (64 shards) | CSA + HCA 압축 | 2026-04-22 | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/) | 1.02T-A42B | 962.4 GiB (34 shards) | hybrid (full + SWA 128) | 2026-04-27 | [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/) | 1T-A50B | 970.3 GiB (175 shards) | hybrid linear + MLA | 2026-05-14 | [inclusionAI/Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T) |
| [Inkling-NVFP4](models/inkling-nvfp4/) | 975B-A41B | 551.3 GiB (34 shards) | relative + sconv | 2026-07-14 | [thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4) |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/) | 550B-A55B | 1044.1 GiB (225 shards) | Transformer-Mamba | 2026-06-03 | [nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) |
| [A.X-K2-FP8](models/ax-k2-fp8/) | 688B-A33B | 646.7 GiB (346 shards) | MLA + sparse (SGA) 61 layer | 2026-07-28 | [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/) | 750B-A37B | 700.4 GiB (39 shards) | 일반 78 layer | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/) | 750B-A37B | 490.2 GiB (53 shards) | 일반 78 layer | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) |

모델명 뒤 정밀도 접미사는 이 저장소의 폴더 규칙입니다. HuggingFace repo에는 표기가 없는 경우도
있는데(예: `deepseek-ai/DeepSeek-V4-Pro`가 곧 FP8 체크포인트), 실제 정밀도는 각 체크포인트의
config에서 읽어 확인했습니다. `python3 -m runner list`로 볼 수 있습니다.

### 측정 시나리오

실제 사용 패턴 3가지(짧은 대화, 문서 요약, 코드 생성)에 concurrency 부하 2단계를 더한 5개입니다.
9개 모델 전부 같은 축으로 측정했습니다.

| 시나리오 | 입력 토큰 | 출력 토큰 | concurrency | 요청 수 | 무엇을 보는가 |
|---|---|---|---|---|---|
| S1. 단일 사용자 | 200 | 200 | 1 | 30 | 줄 서지 않을 때의 순수 latency (기준선) |
| S2. 일반 대화 | 200 | 200 | 8 | 80 | 평범한 챗봇 트래픽 |
| S3. 높은 부하 | 200 | 200 | 32 | 160 | `max-num-seqs 32`를 꽉 채우는 지점 |
| S4. 문서 요약 | 4,000 | 150 | 8 | 40 | 입력이 긴 경우 (RAG, 문서 요약) |
| S5. 코드 생성 | 300 | 1,000 | 8 | 40 | 출력이 긴 경우 (코드 작성, 장문) |

도구는 vLLM 내장 `vllm bench serve`입니다(`--dataset-name random`, `--backend openai-chat`,
`--ignore-eos`, `--seed 42`). `--ignore-eos`로 출력 길이를 고정해 시나리오 간 비교가 가능하게 했고,
시나리오마다 폐기용 워밍업 런을 먼저 돌립니다.

### 추측 디코딩 (MTP)

이 저장소는 모든 모델을 MTP를 켠 구성과 끈 구성으로 각각 측정했습니다. 표의 `off / on`이 그것입니다.

<details>
<summary><b>MTP가 무엇이고 왜 양쪽을 재는가</b></summary>

MTP(Multi-Token Prediction)는 모델에 내장된 추측 디코딩(speculative decoding)입니다. 보통 LLM은
한 스텝에 토큰 하나를 만들지만, MTP는 작은 draft 모듈로 다음 토큰 여러 개를 먼저 예측하고 본 모델이
그것들을 한 번에 검증합니다. 맞은 토큰은 그대로 채택하고 틀린 지점부터 버립니다.

- **채택되면 이득입니다.** 한 번의 forward로 여러 토큰이 나오므로 토큰당 시간(TPOT)이 줄어듭니다.
- **채택률과 무관하게 연산은 늘어납니다.** draft 생성과 검증에 추가 계산이 들어갑니다. GPU가 놀고
  있으면 거의 공짜지만, 배치가 꽉 차면 그 연산이 다른 요청에 쓸 자원을 가져갑니다.
- **draft 개수**는 모델마다 다릅니다(이 저장소에서는 1~5개). 많이 예측하면 잘 맞았을 때 이득이 크고
  틀렸을 때 낭비도 큽니다.

그래서 한쪽만 재면 결론이 틀립니다. 실제로 단일 요청에서 +109%였던 모델이 concurrency 32에서는
-76%였습니다. 켜고 끄는 것은 서버 플래그 하나(`--speculative-config`)이므로 워크로드에 맞춰 고르면
됩니다.

한 가지 지표 함정이 있습니다. MTP를 켜면 **TPOT와 ITL이 갈라집니다.** 한 스텝에서 여러 토큰이
나오므로 ITL은 "스텝 사이 간격", TPOT는 "토큰당 시간"이 되고, 그 비율(ITL/TPOT)이 스텝당 실제
토큰 수입니다. 이 값이 1.00이면 MTP가 실제로는 동작하지 않은 것입니다. 체감 속도는 TPOT로 봐야
합니다.

</details>

### 9개 체크포인트 실측 비교

출력 tok/s이고 `MTP off / on` 형식입니다(Ring은 MTP 항목이 없어 단일 값). 굵은 값은 해당 시나리오
1위입니다. `python3 -m runner overview`로 재생성하고, TTFT와 TPOT, ITL, E2EL은 모델별
benchmark.md에 있습니다.

| 모델 | KV 캐시 | S1 단일 | S2 대화 | S3 부하 | S4 요약 | S5 코드 |
|---|---|---|---|---|---|---|
| GLM-5.2-FP8 | 1,594,304 | 100 / 208 | 570 / 394 | 1733 / 408 | 267 / 402 | 633 / 930 |
| DeepSeek-V4-Pro-FP8 | 733,682 | 72 / 113 | 441 / 315 | 1193 / 549 | 234 / 277 | 468 / 489 |
| MiMo-V2.5-Pro-FP8 | 7,030,052 | 134 / 160 | 657 / 559 | 1464 / 922 | 298 / 531 | 700 / 873 |
| Ring-2.6-1T-FP8 | 3,609,152 | 72 | 353 | 650 | 239 | 403 |
| Inkling-NVFP4 | 2,102,897 | 135 / 178 | 791 / 614 | **2529** / 1376 | 593 / 560 | 907 / 1100 |
| Nemotron-3-Ultra-BF16 | 6,626,846 | 152 / **258** | 744 / 793 | 1248 / 1083 | 553 / **658** | 940 / **1876** |
| A.X-K2-FP8 | 972,672 | 79 | 423 | 1263 | 300 | 503 |
| K-EXAONE-2.0-FP8 | 5,080,534 | 99 / 88 | 511 / 411 | 1243 / 1097 | 417 / 333 | 587 / 432 |
| K-EXAONE-2.0-NVFP4 | **14,644,519** | 150 / 147 | **824** / 668 | 2075 / 1480 | 613 / 596 | 896 / 960 |

KV 캐시는 모델별 기본 `max-model-len` 기준이라 조건이 다르고(대부분 131072, MiMo는 1M,
Nemotron은 262144), K-EXAONE 2개는 vLLM 버전이 달라 나머지 7개와 직접 비교하기 어렵습니다.
A.X-K2는 upstream에 없는 모델이라 지원분을 0.26.0에 이식해 측정했습니다(vLLM과 torch 버전은
나머지 6개와 같습니다).

### Latency 지표 (ms)

throughput만으로는 체감 속도를 알 수 없습니다. 아래는 `MTP off / on` 형식이고 굵은 값은 해당
시나리오, 해당 지표의 최저값입니다. 지표 정의는
[GLM-5.2 benchmark.md](models/glm-5.2-fp8/benchmark.md#용어-정의)에 있습니다.

<details>
<summary><b>S1 단일 사용자</b> (입력 200, 출력 200, c=1)</summary>

| 모델 | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|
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
<summary><b>S2 일반 대화</b> (입력 200, 출력 200, c=8)</summary>

| 모델 | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|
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
<summary><b>S3 높은 부하</b> (입력 200, 출력 200, c=32)</summary>

| 모델 | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|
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
<summary><b>S4 문서 요약</b> (입력 4,000, 출력 150, c=8)</summary>

| 모델 | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|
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
<summary><b>S5 코드 생성</b> (입력 300, 출력 1,000, c=8)</summary>

| 모델 | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|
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

Nemotron의 S3 TTFT가 2693ms로 큰 것은 과부하가 아니라 `--max-num-seqs 16`(레시피 지정값, 다른
모델은 32) 때문입니다. 클라이언트가 32개를 보내도 서버가 16개만 받으므로 나머지가 대기합니다.
GLM의 S3 MTP on에서 TTFT p95가 8250ms로 튀는 것은 첫 웨이브에 한정된 현상이고, TPOT가 같은 방향
(16.43 → 39.41ms)이므로 throughput 하락은 실제입니다. 긴 입력(S4)에서 TTFT tail이 벌어지는 것은
chunked prefill이 여러 요청을 같은 스텝에 묶기 때문이고 이상 현상이 아닙니다.

## Key Findings

**추측 디코딩은 켜는 것이 항상 이득은 아닙니다.** MTP를 켰을 때의 throughput 변화율입니다. draft 토큰
수가 1~5로 다르고 attention도 MLA, CSA+HCA, sliding-window, Mamba로 전부 다른데 concurrency가
오르면 방향이 같아집니다.

| 모델 | draft | S1 단일 | S2 대화 | S3 부하 | S4 요약 | S5 코드 | ITL/TPOT | MTP 작동 |
|---|---|---|---|---|---|---|---|---|
| GLM-5.2-FP8 | 5 | +109.1% | -30.8% | **-76.4%** | +50.7% | +47.0% | 2.81 | O |
| DeepSeek-V4-Pro-FP8 | 2 | +57.2% | -28.4% | -54.0% | +18.2% | +4.4% | 1.86 | O |
| MiMo-V2.5-Pro-FP8 | 1 | +19.7% | -15.0% | -37.0% | +78.2% | +24.8% | 1.67 | O |
| Inkling-NVFP4 | 1 | +32.3% | -22.3% | -45.6% | -5.5% | +21.3% | 1.60 | O |
| Nemotron-3-Ultra-BF16 | 5 | +70.1% | **+6.6%** | -13.2% | +18.9% | **+99.7%** | 4.15 | O |
| K-EXAONE-2.0-FP8 | 1 | -11.3% | -19.5% | -11.8% | -20.0% | -26.5% | **1.00** | **X** |
| K-EXAONE-2.0-NVFP4 | 1 | -2.1% | -18.9% | -28.7% | -2.7% | +7.2% | 1.53 | O |

시나리오별로 갈립니다. 아래 숫자는 MTP를 지원하는 7개 모델 중 throughput이 오른 모델 수입니다
(Ring은 MTP가 없어 제외).

| 시나리오 | MTP로 빨라진 모델 | 해석 |
|---|---|---|
| S1 (c=1) | 7개 중 5개 | GPU가 놀고 있어 draft 연산이 거의 공짜 |
| S2 (c=8) | 7개 중 1개 | 배치가 차기 시작해 draft가 다른 요청의 자원을 가져감 |
| S3 (c=32) | **7개 중 0개** | 전부 느려졌고 최대 -76.4% |
| S4 (c=8, 입력 4000) | 7개 중 4개 | prefill이 지배적이라 decode 경쟁이 덜함 |
| S5 (c=8, 출력 1000) | 7개 중 6개 | decode 스텝이 많아 MTP가 개입할 기회가 큼 |

**concurrency 32에서는 7개 모델 전부 손해입니다.** 반면 S5처럼 출력이 길면 6개가 이득이라, 단순히
"concurrency가 높으면 손해"가 아니라 배치 점유와 decode 길이의 균형 문제입니다. Nemotron만 S2에서도
이득인데 `--max-num-seqs 16`(레시피 지정값, 다른 모델은 32)으로 배치가 얕게 유지되기 때문입니다.

**같은 모델에서 NVFP4가 FP8보다 빨랐습니다.** K-EXAONE 2.0은 두 정밀도를 같은 vLLM에서 측정해 정밀도 효과만
분리됩니다. weights가 700.4에서 490.2 GiB로 30% 줄고 KV 캐시는 2.9배가 되며, S1 +51.7%, S3 +66.9%로 전 시나리오에서
47~67% 빨랐습니다. MTP acceptance는 FP8에서 0.0%, NVFP4에서 38.9~51.8%입니다.

**ITL/TPOT 비율로 MTP 작동 여부를 판별할 수 있습니다.** 이 값이 스텝당 실제 토큰 수이고 1.00이면
활성화되지 않은 상태입니다. K-EXAONE FP8이 그 사례로, acceptance rate 실측도 0.0%였습니다. 서버
로그를 뒤지지 않고 벤치마크 결과만으로 확인할 수 있습니다.

## 검증 환경 (Test Bed)

| 항목 | 값 |
|---|---|
| GPU | NVIDIA B200 x 8 (183,359 MiB each = 1432 GiB), NVLink NV18 풀메시 |
| CPU / RAM / 디스크 | 192 코어 / 1996 GiB / ephemeral NVMe 27 TB |
| 드라이버 / CUDA | 595.71.05 / CUDA 13.2 (AWS `p6-b200.48xlarge`급) |
| vLLM | 0.26.0 (torch 2.11.0+cu130, transformers 5.14.1), K-EXAONE 2개만 nightly + torch 2.13, A.X-K2는 0.26.0 + axk2 이식 |

## 저장소 구성과 문서

| 경로 | 내용 |
|---|---|
| `runner/` | 측정 자동화 (레지스트리, 기동, 벤치마크, 요약, preflight) |
| `scripts/` | 공통 다운로더와 uv 환경 구성 |
| `models/<MODEL>/` | 모델별 `README.md`(띄우는 법과 함정), `uv/`와 `docker/` 기동 경로, `benchmark.md` 결과 분석 |
| `guides/` | 시작하기 전에 읽는 안내 (다운로드 전 HBM 예산 판정) |
| `troubleshooting/` | 부딪힌 뒤 찾는 기록 (uv 환경 문제 12가지, 벤치마크 신뢰성, A.X K2 이식) |

모델별 상세: [GLM-5.2](models/glm-5.2-fp8/benchmark.md), [V4-Pro](models/deepseek-v4-pro-fp8/benchmark.md), [MiMo](models/mimo-2.5-pro-fp8/benchmark.md), [Ring](models/ring-2.6-1t-fp8/benchmark.md),
[Inkling](models/inkling-nvfp4/benchmark.md), [Nemotron](models/nemotron-3-ultra-bf16/benchmark.md), [A.X-K2](models/ax-k2-fp8/benchmark.md), [K-EXAONE FP8](models/k-exaone-2.0-fp8/benchmark.md), [K-EXAONE NVFP4](models/k-exaone-2.0-nvfp4/benchmark.md).
시작 전에 볼 것은 [hbm-budget-estimation.md](guides/hbm-budget-estimation.md)이고,
구성 근거와 부딪힌 문제는 [uv-native-setup-b200.md](troubleshooting/uv-native-setup-b200.md), [benchmark-integrity.md](troubleshooting/benchmark-integrity.md), [axk2-vllm-backport.md](troubleshooting/axk2-vllm-backport.md), [SUMMARY.md](SUMMARY.md)에 있습니다.

## Limitations

- 같은 설정 재측정 시 throughput이 재현되지 않습니다. 원인 미확정이며 JIT 컴파일, 큐 겹침, 워밍업 부재 가설은 배제되었고 TPOT와 ITL 중위값은 일치합니다.
- NVFP4의 출력 품질은 검증하지 않았습니다. 속도와 메모리 이득만 측정했으므로 실사용 전에 확인이 필요합니다.
- KV 캐시는 모델별 기본 `max-model-len`에서 측정해 조건이 통일되지 않았습니다.
- 1M 컨텍스트, DP + EP 구성, Nemotron NVFP4 변형은 측정하지 않았습니다.
- Kimi-K3는 8×B200에 올라가지 않아 제외했습니다. 원본이 이미 MXFP4(4-bit)여서 NVFP4 변환본이
  오히려 79 GiB 더 큽니다. 계산 근거는 [hbm-budget-estimation.md](guides/hbm-budget-estimation.md)에 있습니다.
- A.X-K2는 upstream vLLM에 모델 지원이 없어 SKT 포크의 지원분을 0.26.0에 이식해 측정했습니다.
  기능은 검증했지만(sparse 백엔드 활성, 정답과 tool calling 통과) 공식 조합은 아닙니다. Docker
  경로도 이미지에 이식을 적용할 수 없어 uv만 있습니다. 상세는 [axk2-vllm-backport.md](troubleshooting/axk2-vllm-backport.md)에 있습니다.

## License

MIT. 측정 결과와 문서, `runner` 코드에 적용됩니다. 각 모델 체크포인트는 배포처의
라이선스를 따르므로 사용 전에 해당 모델 카드를 확인하세요.

## Disclaimer

이 저장소는 저자의 개인 견해와 실측 경험을 정리한 것으로, 저자가 재직 중인 회사의 공식 문서나 입장을
대변하지 않습니다. 내용이 공식 문서와 다를 경우 공식 문서가 우선합니다.

수치는 특정 시점의 특정 환경(위 검증 환경 표 참고)에서 측정한 값입니다. vLLM 버전, 드라이버,
체크포인트가 바뀌면 달라질 수 있으므로 도입 판단 전에는 각자의 환경에서 다시 측정하시기를 권합니다.
