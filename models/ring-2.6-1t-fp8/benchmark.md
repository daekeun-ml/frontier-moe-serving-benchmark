# Ring-2.6-1T-FP8 서빙 벤치마크

> **요약**: 1T / 50B active thinking 전용 모델이고, throughput은 이 저장소에서 가장
> 낮지만(S3 c=32에서 649.94 tok/s) TTFT 변동은 가장 작습니다. 레시피에
> `spec_decoding` 항목이 없어 MTP를 켤 대상이 없으므로 단일 구성으로만 측정했습니다.
> 주의할 점은 parser가 없다는 것입니다. `<think>` 태그가 `content`에 그대로 들어오고
> tool calling도 지원되지 않습니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `max-model-len 131072`, `max-num-seqs 32`
구성에서 실측했습니다. 서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에
적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

**추측 디코딩 비교가 없습니다.** 레시피에 `spec_decoding` 항목이 아예 없어(다른 네 모델은
모두 MTP를 제공) 켜고 끌 대상이 없습니다. 이 모델만 단일 구성으로 측정했습니다.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

MTP 항목이 레시피에 없어 단일 구성만 측정했습니다. vLLM 0.26.0, uv,
`--no-enable-prefix-caching`, 시나리오마다 폐기용 워밍업 런 선행. KV 캐시는
3,609,152 토큰입니다.

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.36 | 71.71 | 298 | 310 | 12.50 | 12.50 | 2787 |
| S2. 일반 대화 (c=8) | 1.76 | 352.59 | 833 | 860 | 18.60 | 18.57 | 4538 |
| S3. 높은 부하 (c=32) | 3.25 | 649.94 | 1821 | 1861 | 40.34 | 40.82 | 9841 |
| S4. 문서 요약 (c=8) | 1.60 | 239.38 | 1043 | 2054 | 26.44 | 18.71 | 4977 |
| S5. 코드 생성 (c=8) | 0.40 | 402.86 | 1083 | 1088 | 18.81 | 18.83 | 19859 |

## 분석

### TTFT 변동이 이 저장소에서 가장 작습니다

TTFT p95/p50 비율입니다.

| 시나리오 | Ring | GLM-5.2-FP8 | MiMo | K-EXAONE |
|---|---|---|---|---|
| S1 | **1.0배** | 1.0배 | 1.1배 | 1.0배 |
| S2 | **1.0배** | 1.1배 | 1.1배 | 1.1배 |
| S3 (c=32) | **1.0배** | 1.1배 | 1.4배 | 1.2배 |
| S4 (입력 4,000) | **2.0배** | 5.9배 | 8.4배 | 1.6배 |
| S5 | **1.0배** | 1.1배 | 1.1배 | 1.2배 |

S3(c=32)에서 p50 1821 대 p95 1861ms로 차이가 2%뿐입니다. **긴 입력 시나리오인 S4에서도
2.0배에 머무는 모델은 Ring뿐입니다**(GLM 5.9배, MiMo 8.4배). throughput은 낮지만
tail latency 범위를 예측하기는 쉽습니다.

S4에서 TPOT p50(26.44)이 ITL p50(18.71)보다 큰 것은 이 구간에만 나타납니다.
prefill이 decode 스텝에 끼어들어 첫 토큰 이후 간격을 늘렸다는 뜻입니다.

### TTFT가 다른 모델보다 높습니다

같은 조건(S1, 입력 200토큰, 추측 디코딩 없음)에서 비교하면:

| 모델 | TTFT p50 | 출력 tok/s | active params |
|---|---|---|---|
| MiMo-V2.5-Pro-FP8 | 126 ms | 133.89 | 42B |
| GLM-5.2-FP8 | 191 ms | 99.59 | 39B |
| DeepSeek-V4-Pro-FP8 | 175 ms | 72.08 | 49B |
| **Ring-2.6-1T** | **298 ms** | 71.71 | 50B |

입력이 200토큰뿐인데도 첫 토큰까지 298ms가 걸립니다. prefill 자체가 무거운 것이라기보다
hybrid linear + MLA attention의 초기화 비용으로 보이지만, 이 측정만으로는 원인을
분리하지 못했습니다(레이어별 프로파일링이 필요합니다).

### throughput은 active 파라미터 수와 대체로 반비례합니다

| 모델 | active | S1 tok/s | S3 (c=32) tok/s |
|---|---|---|---|
| GLM-5.2-FP8 | 39B | 99.59 | 1733.38 |
| MiMo | 42B | 133.89 | 1464.44 |
| DeepSeek-V4-Pro-FP8 | 49B | 72.08 | 1193.10 |
| **Ring-2.6-1T** | 50B | 71.71 | **649.94** |

active가 가장 큰 두 모델(V4-Pro 49B, Ring 50B)이 하위권입니다. 다만 MiMo(42B)가
GLM-5.2(39B)보다 S1에서 빠르므로 active 수만으로 설명되지 않습니다. attention 구조
(MiMo의 sliding-window)가 함께 작용합니다.

### KV 캐시는 중간 수준입니다

| 모델 | KV 캐시 | attention |
|---|---|---|
| MiMo-V2.5-Pro-FP8 | 7,030,052 | hybrid (full + SWA 128, 6:1) |
| K-EXAONE-2.0-FP8 | 5,080,534 | 일반 |
| **Ring-2.6-1T** | **3,609,152** | hybrid linear + MLA |
| GLM-5.2-FP8 | 1,594,304 | MLA 78 layer 전부 |
| DeepSeek-V4-Pro-FP8 | 733,682 | CSA + HCA 압축 |

Ring은 linear attention 레이어를 섞어 GLM-5.2의 2.3배를 확보합니다. MiMo보다는 작은데,
`max-model-len`이 131072(모델의 네이티브 상한)로 MiMo의 1M보다 짧다는 점도 함께
고려해야 합니다.

## 이 모델의 특이사항

### thinking 전용이고 파서가 없습니다

Ring-2.6-1T는 추론을 켜고 끄는 switch가 없습니다. `<think>...</think>`를 출력한 뒤
최종 답변을 생성하며, 추론 깊이는 `reasoning_effort`(low/medium/high, 기본 high)로 조절합니다.

레시피의 `features`가 비어 있어 `--reasoning-parser`를 붙이지 않는 것이 기본 구성이고,
그 결과 **`<think>` 태그가 `content`에 그대로 들어옵니다.** 실측 응답:

```
'\n<think>\nThe user asks: "17 * 19는 얼마야? ..."
```

클라이언트에서 분리해야 합니다([client_example.py](client_example.py)의
`split_thinking()` 참고).

### tool calling을 지원하지 않습니다

파서 없이 `tools`를 보내면 vLLM이 거부합니다(실측).

```
HTTP 400: "auto" tool choice requires --enable-auto-tool-choice and
          --tool-call-parser to be set
```

그리고 **vLLM 0.26.0에 Ring/Bailing 전용 파서가 없습니다.** 설치된 파서 목록을
확인했습니다(`inkling`, `glm47_moe`, `deepseekv4_engine`, `hermes`, `pythonic` 등은
있으나 `ring`/`bailing` 계열 없음). 레시피가 `tool_calling` 항목을 비워둔 것과 일치합니다.
범용 파서로 시도해볼 수는 있지만 Ring의 출력 형식과 맞는지는 검증되지 않았습니다.

## 테스트 시나리오

다른 모델과 동일한 5개 축입니다.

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
python3 -m runner bench ring-2.6-1t-fp8 --spec off
```

## 측정하지 않은 것 (한계)

1. **추측 디코딩**: 레시피에 항목이 없어 비교 대상이 없습니다. 다른 네 모델은 모두
   MTP를 제공합니다.
2. **TTFT가 높은 원인**: hybrid linear + MLA 구조의 어느 부분이 기여하는지 분리하지
   못했습니다. 레이어별 프로파일링이 필요합니다.
3. **Docker 경로 성능**: 기동과 정답 검증만 했고 벤치마크는 uv에서만 돌렸습니다.
4. **`reasoning_effort` 별 비용**: low/medium/high가 토큰 사용량과 지연에 주는 차이를
   측정하지 않았습니다. thinking 전용 모델에서는 이 설정이 주요 성능 조절 변수입니다.
5. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: 다른 모델과 같은 한계입니다.
6. **`--max-num-seqs` 튜닝**: 32 고정입니다.

## 참고 링크

- [vLLM Ring-2.6-1T recipe](https://recipes.vllm.ai/inclusionAI/Ring-2.6-1T)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/inclusionAI/Ring-2.6-1T.yaml)
- [vllm#41185](https://github.com/vllm-project/vllm/pull/41185): BailingMoeV2.5 MLA RoPE fix (0.20.1에 포함)
- [GLM-5.2](../glm-5.2-fp8/benchmark.md), [V4-Pro](../deepseek-v4-pro-fp8/benchmark.md), [MiMo](../mimo-2.5-pro-fp8/benchmark.md)
