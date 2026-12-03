# NVIDIA Nemotron-3-Ultra-550B-BF16 서빙 벤치마크 (2026년 8월)

[현재 Docker 실행 방법과 측정 결과](README_ko.md) | [12개 모델 비교](../../README_ko.md#모델-비교-결과)

8월 측정에서 MTP를 켜면 출력 1,000토큰을 생성하는 S5의 처리량이 99.7% 늘었습니다. 동시 요청 32개인 S3에서는 13.2% 줄었습니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `kv-cache-dtype fp8`, `max-model-len 262144`,
`max-num-seqs 16`, `gpu-memory-utilization 0.90`, `--mamba-backend triton`,
`--mamba-ssm-cache-dtype float32`, `--async-scheduling` 설정으로 측정했습니다.
플래그 근거는 [uv/serve.sh](uv/serve.sh)에 항목별로 적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

Nemotron은 어텐션과 Mamba 레이어를 함께 씁니다. 8월에 사용한 레시피에는 B200이 `verified`로 표시돼 있습니다.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

두 구성의 측정 조건은 같습니다(vLLM 0.26.0, uv, `--no-enable-prefix-caching`,
시나리오마다 워밍업 후 측정).

KV 캐시가 구성별로 크게 다릅니다: MTP off에서 6,626,846, on에서 3,980,930 토큰입니다.
draft 모델(5 layer)이 BF16으로 로드되어 메모리를 상당히 차지합니다. 다른 모델은
차이가 5% 이내인데 여기만 40%가 줄어듭니다.

### MTP on (draft 5, 레시피 기본)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 요청 | 1.29 | 258.40 | 151 | 157 | 3.10 | 10.49 | 768 |
| S2. 일반 대화 (c=8) | 3.97 | 793.22 | 182 | 348 | 8.93 | 18.72 | 2031 |
| S3. 높은 부하 (c=32) | 5.42 | 1083.31 | 3159 | 3541 | 14.05 | 24.70 | 5939 |
| S4. 문서 요약 (c=8) | 4.39 | 657.91 | 374 | 844 | 9.37 | 18.34 | 1767 |
| S5. 코드 생성 (c=8) | 1.88 | **1876.31** | 178 | 304 | **3.88** | 16.09 | 4053 |

### MTP off

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 요청 | 0.76 | 151.92 | 141 | 145 | 5.91 | 5.90 | 1316 |
| S2. 일반 대화 (c=8) | 3.72 | 743.90 | 266 | 290 | 9.46 | 9.62 | 2147 |
| S3. 높은 부하 (c=32) | 6.24 | 1248.33 | 2693 | 2847 | 12.17 | 11.84 | 5111 |
| S4. 문서 요약 (c=8) | 3.69 | 553.35 | 785 | 816 | 9.31 | 9.49 | 2171 |
| S5. 코드 생성 (c=8) | 0.94 | 939.54 | 252 | 271 | 8.31 | 15.20 | 8550 |

## 분석

### MTP 이득이 이 저장소에서 가장 크고 손실은 가장 작습니다

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 요청 | **+70.1%** | +47.5% (5.91 → 3.10) | 3.38 |
| S2. 일반 대화 (c=8) | **+6.6%** | +5.7% (9.46 → 8.93) | 2.10 |
| S3. 높은 부하 (c=32) | -13.2% | -15.4% (12.17 → 14.05) | 1.76 |
| S4. 문서 요약 (c=8) | **+18.9%** | -0.7% (9.31 → 9.37) | 1.96 |
| S5. 코드 생성 (c=8) | **+99.7%** | +53.3% (8.31 → 3.88) | 4.15 |

TPOT 변화에서 `+`는 토큰당 시간이 줄었다는 뜻입니다.

MTP를 켜면 5개 시나리오 중 4개에서 처리량이 증가했습니다. 동시 요청 32개에서는 13.2% 감소했습니다.

### 장문 생성에서 MTP 이득이 가장 큽니다 (+99.7%)

S5에서는 MTP를 켰을 때 처리량이 939.54에서 1,876.31 tok/s로 늘고, 전체 응답 시간의 중앙값은 8,550 ms에서 4,053 ms로 줄었습니다.

### 단일 요청 throughput이 6개 모델 중 1위입니다

MTP on, S1 기준입니다.

| 모델 | S1 출력 tok/s | TPOT p50 |
|---|---|---|
| **Nemotron-3-Ultra** | **258.40** | **3.10 ms** |
| GLM-5.2-FP8 | 208.25 | 4.69 ms |
| Inkling-NVFP4 | 178.46 | 4.54 ms |
| MiMo-V2.5-Pro-FP8 | 160.30 | 5.57 ms |
| DeepSeek-V4-Pro-FP8 | 113.33 | 8.03 ms |

표에 있는 모델 중 Nemotron이 단일 요청에서 가장 빨랐습니다.

### S3(c=32)에서 TTFT가 높습니다

8월에는 `--max-num-seqs 16`으로 실행해 동시 요청 32개 중 16개가 차례를 기다렸습니다. 첫 토큰 지연의 중앙값은 MTP를 껐을 때 2,693 ms, 켰을 때 3,159 ms였습니다.

### MTP on에서 TPOT와 ITL이 3~4배 갈라집니다

S5에서 TPOT 3.88ms 대 ITL 16.09ms로 4.15배입니다. 이 저장소에서 가장 큰 격차입니다.
한 스텝에서 4개 이상 토큰이 나오므로 스텝 간격(ITL)은 길고 토큰당 시간(TPOT)은
짧습니다.

**체감 속도는 TPOT로 봐야 합니다.** ITL만 보면 MTP off(15.20ms)와 on(16.09ms)이
거의 같아 보여서 이득이 없다고 오판합니다.

## 테스트 시나리오

다른 모델과 동일한 5개 축입니다.

| 시나리오 | 입력 토큰 | 출력 토큰 | concurrency | 요청 수 |
|---|---|---|---|---|
| S1. 단일 요청 | 200 | 200 | 1 | 30 |
| S2. 일반 대화 부하 | 200 | 200 | 8 | 80 |
| S3. 높은 부하 | 200 | 200 | 32 | 160 |
| S4. 문서 요약형 | 4,000 | 150 | 8 | 40 |
| S5. 코드 생성형 | 300 | 1,000 | 8 | 40 |

`--max-num-seqs 16`(레시피 지정값)이므로 S3의 concurrency 32는 이 상한을 넘습니다.
BF16 가중치 1044 GiB로 KV 예산이 빠듯해 레시피가 낮게 잡은 값입니다.

도구: `vllm bench serve` (`--dataset-name random`, `--backend openai-chat`,
`--ignore-eos`, `--seed 42`). 실행은 `python3 -m runner bench`입니다.

## 측정하지 않은 것 (한계)

1. **NVFP4 변형**: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`는
   `vram_minimum_gb: 330`으로 BF16(1320)의 1/4입니다. KV 예산이 크게 늘어
   `--max-num-seqs`를 올릴 수 있으므로 concurrency 시나리오가 달라집니다. 미측정.
2. **`--max-num-seqs` 튜닝**: 16(레시피 지정값) 고정입니다. S3(c=32)이 이 상한을
   넘어 큐 대기가 섞여 있으므로, concurrency throughput은 과소평가된 값입니다.
3. **262144 컨텍스트**: 모델의 네이티브 상한으로 서버를 띄웠지만 벤치마크는
   최대 4,000 토큰 입력까지만 측정했습니다.
4. **Mamba 관련 튜닝**: `--mamba-backend triton`과
   `--mamba-ssm-cache-dtype float32`를 레시피 지정값으로 고정했습니다.
   다른 backend나 dtype의 영향은 모릅니다.
5. **Docker 경로 성능**: 기동과 정답 검증만 했습니다(AWS DLC 0.26.0, KV 3,980,930
   토큰으로 uv와 동일).
6. **KV offload**: 레시피에 `offloading_cpu: verified`와 `offloading_fs: verified`가
   있습니다. 이 모델은 KV 예산이 빠듯하므로 실용적 가치가 있을 수 있으나 미측정.
7. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: 다른 모델과 같은 한계입니다.

## 참고 링크

- [vLLM Nemotron-3-Ultra recipe](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.yaml)
- [BF16 체크포인트](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16)와 [NVFP4 변형](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4)
- [GLM-5.2](../glm-5.2-fp8/benchmark.md), [V4-Pro](../deepseek-v4-pro-fp8/benchmark.md), [MiMo](../mimo-2.5-pro-fp8/benchmark.md), [Ring](../ring-2.6-1t-fp8/benchmark.md), [Inkling](../inkling-nvfp4/benchmark.md)
