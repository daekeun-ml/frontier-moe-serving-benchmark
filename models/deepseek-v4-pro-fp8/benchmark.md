# DeepSeek-V4-Pro-FP8 서빙 벤치마크

> **요약**: 1.6T / 49B active MoE로 이 저장소에서 토큰당 KV가 가장 가볍지만(CSA/HCA 압축)
> weights 805.3 GiB 때문에 총 KV 예산은 733,682 토큰으로 작은 편입니다. MTP는 단일
> 요청에서 +57.2%(스텝당 1.86토큰) 빨라지지만 concurrency 32에서는 54.0% 낮아지므로
> 다중 사용자 서빙에서는 끄는 편이 유리합니다. B200 8장은 vLLM 레시피의 공식 검증
> 목록에 없는 구성이라는 점을 함께 봐야 합니다.

B200 ×8 (183 GiB, NVLink 풀메시), **TP=8 + expert parallel**, FP8 KV 캐시,
`block-size 256`, `max-model-len 131072`, `max-num-seqs 32` 구성에서 실측했습니다.
서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에 항목별로 적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

**B200 8장은 vLLM 레시피의 권장 배포 목록에 없습니다**(B300, H200, MI355X, GB200 NVL4만).
권장 목록에는 없지만 서버 기동과 정상 응답을 확인했으며, 아래는 해당 구성의 측정 결과입니다.
이 저장소가 측정한 8개 체크포인트 중
레시피가 B200을 공식 검증한 것은 Nemotron-3-Ultra 하나뿐입니다
([README](../../README_ko.md#이-저장소가-필요한-이유) 참고).

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

두 구성의 측정 조건은 같습니다(vLLM 0.26.0, uv, `--no-enable-prefix-caching`,
시나리오마다 폐기용 워밍업 런 선행). KV 캐시는 733,682 토큰입니다.

### MTP off (레시피 기본, 추측 디코딩은 opt-in)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.36 | 72.08 | 175 | 179 | 13.07 | 13.01 | 2775 |
| S2. 일반 대화 (c=8) | 2.20 | 440.61 | 324 | 472 | 16.53 | 16.57 | 3616 |
| S3. 높은 부하 (c=32) | 5.97 | 1193.10 | 580 | 630 | 23.99 | 24.04 | 5357 |
| S4. 문서 요약 (c=8) | 1.56 | 234.13 | 1100 | 3729 | 23.74 | 16.72 | 4644 |
| S5. 코드 생성 (c=8) | 0.47 | 468.27 | 330 | 366 | 16.77 | 16.78 | 17085 |

### MTP on (draft 2 토큰)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.57 | 113.33 | 185 | 189 | 8.03 | 14.95 | 1778 |
| S2. 일반 대화 (c=8) | 1.58 | 315.33 | 210 | 380 | 17.34 | 23.67 | 3696 |
| S3. 높은 부하 (c=32) | 2.75 | 549.35 | 372 | 650 | 35.31 | 32.71 | 7432 |
| S4. 문서 요약 (c=8) | 1.85 | 276.83 | 467 | 2024 | 23.49 | 23.83 | 4131 |
| S5. 코드 생성 (c=8) | 0.49 | 488.74 | 211 | 383 | 13.72 | 23.76 | 14065 |

## 분석

### MTP 트레이드오프가 GLM-5.2와 동일하게 재현됩니다

draft 토큰 수가 다른데도(V4-Pro 2개, GLM-5.2 5개) 방향이 같습니다.

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 사용자 | **+57.2%** | +38.5% (13.07 → 8.03) | 1.86 |
| S2. 일반 대화 (c=8) | -28.4% | -4.9% (16.53 → 17.34) | 1.37 |
| S3. 높은 부하 (c=32) | **-54.0%** | **-47.2%** (23.99 → 35.31) | 0.93 |
| S4. 문서 요약 (c=8) | +18.2% | +1.1% (23.74 → 23.49) | 1.01 |
| S5. 코드 생성 (c=8) | +4.4% | +18.2% (16.77 → 13.72) | 1.73 |

TPOT는 낮을수록 좋으므로 `+`가 빨라진 것입니다. ITL/TPOT는 스텝당 실제 토큰 수입니다.

S1에서 TPOT가 38.5% 빨라지고 스텝당 평균 1.86토큰이 생성됩니다. draft token이
정상적으로 채택되고 있음을 보여줍니다. 그러나 c=32(S3)에서는 TPOT가 47.2% 느려지고
ITL/TPOT가 0.93으로 1 미만이 됩니다. 배치가 가득 차면 draft 연산의 여유가 없고, 채택되지 않은 draft의
비용만 남습니다.

**S2에서는 throughput과 요청별 latency의 방향이 다릅니다.** throughput은 -28.4%인데 median E2EL은 3616 → 3696ms로
거의 같고 TTFT는 324 → 210ms로 오히려 좋아졌습니다. 즉 개별 요청의 체감은 나빠지지
않았고, 떨어진 것은 **동시 8개를 소화하는 능력**입니다. GLM-5.2 S2에서도 같은 구조가
관측됩니다.

### MTP가 켜지면 TPOT와 ITL이 갈라집니다

S1에서 TPOT p50 8.03ms 대 ITL p50 14.95ms로 1.86배입니다. MTP off에서는 13.07과
13.01ms로 같습니다.

한 스텝에서 여러 토큰이 나오므로 ITL은 스텝 간격, TPOT는 토큰당 시간이 됩니다.
14.95 / 8.03 = 1.86이 스텝당 실제 토큰 수입니다. **체감 속도는 TPOT로 봐야 합니다.**

### V4-Pro는 GLM-5.2보다 느리지만 토큰당 KV가 가볍습니다

같은 하드웨어, 같은 시나리오(둘 다 MTP off, S1 단일 요청):

| | GLM-5.2-FP8 | DeepSeek-V4-Pro-FP8 |
|---|---|---|
| weights | 703.7 GiB | 805.3 GiB |
| 파라미터 | 743B / 39B active | 1.6T / 49B active |
| 출력 tok/s (S1) | 99.59 | **72.08** |
| TPOT p50 (S1) | 9.12 ms | 13.07 ms |
| 출력 tok/s (S3, c=32) | 1733.38 | 1193.10 |
| **KV 캐시 (max-model-len 131072)** | 1,594,304 토큰 | **733,682 토큰** |

V4-Pro의 단일 요청 속도가 약 72%인 것은 1.6T / 49B active라는 크기의 결과입니다.

KV 캐시 토큰 수가 절반인 점은 주의해서 읽어야 합니다. V4-Pro는 CSA/HCA 압축으로
**토큰당 KV가 훨씬 작지만**, weights가 100 GiB 더 크고 expert parallel로 dense
파라미터가 복제되어 **KV에 쓸 수 있는 메모리 예산 자체가 작습니다.** 즉 "토큰당 비용이
싸다"와 "총 캐시 토큰이 많다"는 다른 축입니다.

### 긴 입력에서는 TTFT tail latency가 증가합니다

TTFT p95/p50 비율입니다.

| 시나리오 | 입력 | MTP off | MTP on |
|---|---|---|---|
| S1 | 200 | 1.0배 | 1.0배 |
| S2 | 200 | 1.5배 | 1.8배 |
| S3 | 200 | 1.1배 | 1.7배 |
| **S4** | **4,000** | **3.4배** | **4.3배** |
| S5 | 300 | 1.1배 | 1.8배 |

S4에서 비율이 높아지는 것은 chunked prefill이 여러 요청을 같은 스텝에 묶어 처리하기 때문입니다.
그 요청들은 동일한 시각에 첫 토큰을 받으므로 TTFT가 계단식으로 나뉩니다. 서버 큐
(`vllm:num_requests_waiting`)는 전 구간 0이었습니다. 측정 오류나 queue 대기로 발생한
현상은 아닙니다.

### 입력이 길면 TTFT가 오르고 총 tok/s가 과장됩니다

S4의 총 tok/s가 큰 것은 입력 160,160토큰을 처리한 prefill throughput이 합산된
값이기 때문입니다. 사용자 체감 생성 속도는 출력 tok/s(234.13)를 봐야 합니다.

## 테스트 시나리오

GLM-5.2와 동일한 5개 축입니다(모델 간 비교를 위해 맞췄습니다).

| 시나리오 | 입력 토큰 | 출력 토큰 | concurrency | 요청 수 |
|---|---|---|---|---|
| S1. 단일 사용자 | 200 | 200 | 1 | 30 |
| S2. 일반 대화 부하 | 200 | 200 | 8 | 80 |
| S3. 높은 부하 | 200 | 200 | 32 | 160 |
| S4. 문서 요약형 | 4,000 | 150 | 8 | 40 |
| S5. 코드 생성형 | 300 | 1,000 | 8 | 40 |

도구: `vllm bench serve` (`--dataset-name random`, `--backend openai-chat`,
`--ignore-eos`, `--seed 42`). 실행은 `python3 -m runner bench`입니다.

## 재현 방법

```bash
python3 -m runner bench deepseek-v4-pro-fp8 --spec off
python3 -m runner bench deepseek-v4-pro-fp8 --spec on
python3 -m runner compare models/deepseek-v4-pro-fp8/bench-results-spec-off \
                          models/deepseek-v4-pro-fp8/bench-results-spec-on \
                          --label-a "spec off" --label-b "spec on"
```

## 측정하지 않은 것 (한계)

1. **DP + EP 구성**: 레시피가 B300/H200에 권장하는 `--data-parallel-size 8`을 쓰지 않고
   기본 전략인 `single_node_tep`(TP8 + EP)로 측정했습니다. DP는 dense 파라미터를 랭크별로
   복제하므로 B200(183 GiB)에서 메모리 여유를 확인해야 합니다.
2. **Docker 경로 성능**: 기동과 정답 검증은 양쪽 모두 했습니다(KV 캐시 uv 733,682 대
   Docker 733,943 토큰으로 거의 동일). 벤치마크는 uv 경로에서만 돌렸습니다.
3. **Think Max 모드**: `--max-model-len >= 393216`이 필요한데 131072로 측정했습니다.
4. **DSpark 변형**: `deepseek-ai/DeepSeek-V4-Pro-DSpark`(draft 7토큰)는 별도
   체크포인트이고 vLLM nightly가 필요합니다. 미측정.
5. **NVFP4 변형**: `nvidia/DeepSeek-V4-Pro-NVFP4`는 약 465 GB로 더 작지만
   `deep_gemm_mega_moe`를 못 씁니다. 미측정.
6. **1M 컨텍스트**: KV 733,682 토큰(131K 설정)이므로 1M 단일 시퀀스는 여유가 있으나
   concurrency가 크게 제한됩니다. 미측정.
7. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: GLM-5.2와 같은 한계입니다.
8. **`--max-num-seqs` 튜닝**: 32 고정입니다. 레시피는 H200에 16, MI355X에 128~512를
   씁니다. S3(c=32)이 이 값과 맞물리므로 올리면 결과가 달라집니다.

## 참고 링크

- [vLLM DeepSeek-V4-Pro recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4-Pro.yaml): CUDA용 정확한 인자의 출처
- [GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md): 같은 시나리오의 비교 대상
