# MiMo-V2.5-Pro-FP8 서빙 벤치마크

> **요약**: hybrid attention(full-attention과 sliding-window 128을 6:1로 섞음) 덕분에
> `max-model-len` 1M에서도 KV 캐시 7,030,052 토큰을 확보하는 긴 컨텍스트 중심 모델입니다.
> MTP는 draft 1개라 이득도 손실도 작습니다. 단일 요청 +19.7%, concurrency 32에서
> -37.0%로 세 모델 중 손실이 가장 작지만 다중 사용자 서빙에서는 여전히 끄는 편이
> 유리합니다. uv 경로에서는 `nvidia-cutlass-dsl` 4.6.0 버그로 서버 기동이 실패하므로
> 버전 override가 필요합니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `gpu-memory-utilization 0.95`,
`max-model-len auto`(→ 1,048,576으로 해석됨), `max-num-seqs 32` 구성에서 실측했습니다.
서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에 항목별로 적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

두 구성의 측정 조건은 같습니다(vLLM 0.26.0, uv, `--no-enable-prefix-caching`,
시나리오마다 폐기용 워밍업 런 선행). KV 캐시는 MTP off에서 7,030,052,
on에서 6,885,034 토큰입니다.

### MTP off (레시피 기본, 추측 디코딩은 opt-in)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.67 | 133.89 | 126 | 137 | 6.86 | 6.86 | 1491 |
| S2. 일반 대화 (c=8) | 3.29 | 657.49 | 230 | 258 | 11.06 | 11.12 | 2431 |
| S3. 높은 부하 (c=32) | 7.32 | 1464.44 | 386 | 549 | 20.00 | 19.64 | 4363 |
| S4. 문서 요약 (c=8) | 1.99 | 297.83 | 634 | 5307 | 14.13 | 11.09 | 2649 |
| S5. 코드 생성 (c=8) | 0.70 | 700.05 | 248 | 274 | 11.19 | 11.21 | 11439 |

### MTP on (draft 1 토큰)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.80 | 160.30 | 129 | 138 | 5.57 | 9.30 | 1242 |
| S2. 일반 대화 (c=8) | 2.80 | 559.08 | 138 | 2440 | 11.47 | 13.83 | 2449 |
| S3. 높은 부하 (c=32) | 4.61 | 921.92 | 365 | 2888 | 29.63 | 24.78 | 6741 |
| S4. 문서 요약 (c=8) | 3.54 | 530.64 | 302 | 917 | 12.59 | 13.64 | 2210 |
| S5. 코드 생성 (c=8) | 0.87 | 873.42 | 139 | 281 | 8.83 | 14.08 | 9014 |

## 분석

### hybrid attention이 KV 캐시를 크게 늘립니다

`max-model-len auto`(=1M)로 띄웠을 때 KV 캐시가 **7,030,052 토큰**이고, 이 저장소
6개 모델 중 가장 큽니다.

| 모델 | KV 캐시 (토큰) | attention |
|---|---|---|
| **MiMo-V2.5-Pro** | **7,030,052** | hybrid (full + sliding-window 128) |
| K-EXAONE-2.0-FP8 | 5,080,534 | 일반 |
| GLM-5.2-FP8 | 1,594,304 | MLA 78 layer |
| DeepSeek-V4-Pro-FP8 | 733,682 | CSA + HCA 압축 |

sliding-window layer는 최근 128토큰만 캐시하므로 컨텍스트 길이에 비례해 늘지
않습니다. full attention layer만 전체를 캐시합니다. **긴 컨텍스트 concurrency가 필요한
워크로드에 이 구조가 유리합니다.**

### MTP 트레이드오프가 세 번째 모델에서도 재현됩니다

draft가 1개뿐인데도 GLM-5.2(5개), V4-Pro(2개)와 방향이 같습니다.

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 사용자 | **+19.7%** | +18.8% (6.86 → 5.57) | 1.67 |
| S2. 일반 대화 (c=8) | -15.0% | -3.7% (11.06 → 11.47) | 1.21 |
| S3. 높은 부하 (c=32) | **-37.0%** | **-48.1%** (20.00 → 29.63) | 0.84 |
| S4. 문서 요약 (c=8) | +78.2% | +10.9% (14.13 → 12.59) | 1.08 |
| S5. 코드 생성 (c=8) | +24.8% | +21.1% (11.19 → 8.83) | 1.60 |

TPOT는 낮을수록 좋으므로 `+`가 빨라진 것입니다.

**MiMo는 세 모델 중 손실이 가장 작습니다**(S3 -37.0% 대 GLM -76.4%, V4-Pro -54.0%).
draft가 1개라 배치에 얹는 추가 연산이 가장 적기 때문입니다. 즉 draft 수는
단일 요청의 성능 향상과 concurrency 환경의 성능 저하에 모두 영향을 주는 변수입니다.

### acceptance rate가 높다고 이득이 큰 것은 아닙니다

MiMo의 acceptance rate는 65~67%로 이 저장소에서 가장 높은데, S1 이득은 +19.7%로
가장 작습니다.

| 모델 | draft | acceptance | S1 이득 | ITL/TPOT |
|---|---|---|---|---|
| GLM-5.2-FP8 | 5 | 30~59% | +109.1% | 2.81 |
| DeepSeek-V4-Pro-FP8 | 2 | 40~67% | +57.2% | 1.86 |
| **MiMo-V2.5-Pro** | **1** | **65~67%** | **+19.7%** | 1.67 |

이득은 acceptance가 아니라 **acceptance × draft 길이**에서 나옵니다. draft 1개면
아무리 잘 맞혀도 스텝당 최대 2토큰이 한계입니다(실측 1.67).

### MTP가 켜지면 TPOT와 ITL이 갈라집니다

S1에서 TPOT 5.57ms 대 ITL 9.30ms로 1.67배입니다. MTP off에서는 둘 다 6.86ms입니다.
한 스텝에서 여러 토큰이 나오므로 ITL은 스텝 간격, TPOT는 토큰당 시간이 됩니다.
**체감 속도는 TPOT로 봐야 합니다.**

### MTP off에서는 긴 입력의 TTFT tail latency가 증가합니다

TTFT p95/p50 비율입니다.

| 시나리오 | 입력 | MTP off | MTP on |
|---|---|---|---|
| S1 | 200 | 1.1배 | 1.1배 |
| S2 | 200 | 1.1배 | 17.6배 |
| S3 | 200 | 1.4배 | 7.9배 |
| **S4** | **4,000** | **8.4배** | 3.0배 |
| S5 | 300 | 1.1배 | 2.0배 |

MTP off에서는 S4의 비율만 높아집니다. chunked prefill이 여러 요청을 같은 스텝에 묶어
처리해 해당 요청들이 같은 시각에 첫 토큰을 받기 때문입니다.

MTP on에서는 S2와 S3의 비율도 높아집니다. 다만 최대 지연이 duration의 9~15%이고
TPOT가 throughput 변화와 같은 방향을 가리키므로, throughput 수치 자체는 유효합니다.

## 테스트 시나리오

다른 모델과 동일한 5개 축입니다(모델 간 비교를 위해 맞췄습니다).

| 시나리오 | 입력 토큰 | 출력 토큰 | concurrency | 요청 수 |
|---|---|---|---|---|
| S1. 단일 사용자 | 200 | 200 | 1 | 30 |
| S2. 일반 대화 부하 | 200 | 200 | 8 | 80 |
| S3. 높은 부하 | 200 | 200 | 32 | 160 |
| S4. 문서 요약형 | 4,000 | 150 | 8 | 40 |
| S5. 코드 생성형 | 300 | 1,000 | 8 | 40 |

도구: `vllm bench serve` (`--dataset-name random`, `--backend openai-chat`,
`--ignore-eos`, `--seed 42`). 실행은 `python3 -m runner bench`입니다.

## 서버 기동 문제: cutlass-dsl 4.6.0 버그

uv 경로에서 MiMo 서버 기동이 실패했습니다. 가중치 로딩과 torch.compile을 마친 뒤
CuTeDSL warmup에서 worker process 8개가 모두 종료됐습니다.

```
RuntimeError: Worker failed with error '
error[TYPE_UNSTABLE_JOIN]: `n_block_first` has type `None` on one path and `Int32` on another.
    --> vllm/vllm_flash_attn/cute/flash_fwd_sm100.py:1484
```

vLLM의 알려진 버그입니다([vllm#51286](https://github.com/vllm-project/vllm/issues/51286)):
FA4 SM100 커널의 `is_split_kv=True` 경로에서 `n_block_first`가 `scf.if` 영역 안에서
처음 정의되어 타입이 갈립니다. 이슈에 실측 표가 있고, `nvidia-cutlass-dsl`
4.6.0/4.6.1은 실패, 4.6.2/4.7.0은 정상입니다.

vLLM 0.26.0이 4.6.0을 pin하므로 pyproject.toml의 `override-dependencies`로
**4.7.0으로 올려 해결했습니다.**

한 가지 기록해 둘 점: **AWS DLC 이미지는 4.6.0인데도 정상 기동했습니다.**
동일 모델, 동일 vLLM 버전, 동일 GPU인데 결과가 달랐습니다. 이슈도 "whether it errors
depends on the DSL version"이라고만 적고 있어, 무엇이 split-KV 경로를 타게 만드는지는
확정하지 못했습니다. uv 경로에서는 재현이 100% 결정적이었습니다.

## 재현 방법

```bash
python3 -m runner bench mimo-2.5-pro-fp8 --spec off
python3 -m runner bench mimo-2.5-pro-fp8 --spec on
python3 -m runner compare models/mimo-2.5-pro-fp8/bench-results-spec-off \
                          models/mimo-2.5-pro-fp8/bench-results-spec-on \
                          --label-a "spec off" --label-b "spec on"
```

## 측정하지 않은 것 (한계)

1. **Docker 경로 성능**: 기동과 정답 검증은 양쪽 모두 했습니다(KV 캐시 uv 7,030,052 대
   Docker 7,046,219 토큰으로 거의 동일). 벤치마크는 uv 경로에서만 돌렸습니다.
2. **1M 컨텍스트**: `max-model-len auto`가 1,048,576으로 해석되어 서버는 1M을
   받아들이지만, 벤치마크는 최대 4,000 토큰 입력까지만 측정했습니다.
3. **레시피 전용 이미지**: 레시피는 `vllm/vllm-openai:mimov25-cu129`를 권합니다
   (0.21.0 시점 문구). 0.26.0 stable로 동작함을 확인했으므로 전용 이미지는 쓰지 않았고,
   따라서 두 이미지 간 성능 차이는 모릅니다.
4. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: 다른 모델과 같은 한계입니다.
5. **`--max-num-seqs` 튜닝**: 32 고정입니다. KV 캐시가 7M 토큰이라 여유가 크므로
   올리면 S3 throughput이 더 오를 가능성이 있습니다.
6. **`reasoning_content` 분리**: `--reasoning-parser mimo`를 붙였지만 응답의
   `reasoning_content`는 비어 있고 `content`에 최종 답만 옵니다(GLM-5.2와 같은 현상).
   추론 자체는 동작합니다(어려운 문제에서 776토큰 사용을 확인).

## 참고 링크

- [vLLM MiMo-V2.5-Pro recipe](https://recipes.vllm.ai/XiaomiMiMo/MiMo-V2.5-Pro)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/XiaomiMiMo/MiMo-V2.5-Pro.yaml)
- [vllm#51286](https://github.com/vllm-project/vllm/issues/51286): cutlass-dsl 4.6.0 FA4 버그
- [GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md)와 [V4-Pro benchmark.md](../deepseek-v4-pro-fp8/benchmark.md)
