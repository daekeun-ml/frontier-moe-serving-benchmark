# Inkling-NVFP4 서빙 벤치마크

> **요약**: NVFP4(4-bit) 체크포인트로 이 저장소 6개 모델 중 throughput과 tail latency가
> 모두 가장 좋습니다(S3 c=32에서 2528.57 tok/s, 2위의 1.46배). MTP는 단일 요청에서만
> +32.3% 이득이고 c=8부터 이미 -22.3%로 손해로 돌아서므로, 단일 사용자 경로 외에는
> 끄는 편이 유리합니다. 주의할 점은 uv 경로에서 `scipy` 설치가 기동의 전제라는 것입니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `max-model-len 131072`, `max-num-seqs 32`
구성에서 실측했습니다. 서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에
항목별로 적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

두 구성의 측정 조건은 같습니다(vLLM 0.26.0, uv, `--no-enable-prefix-caching`,
시나리오마다 폐기용 워밍업 런 선행). KV 캐시는 MTP off에서 2,102,897,
on에서 1,820,280 토큰입니다.

### MTP off

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.67 | 134.91 | 205 | 208 | 6.42 | 6.41 | 1482 |
| S2. 일반 대화 (c=8) | 3.95 | 790.76 | 400 | 422 | 8.16 | 8.20 | 2023 |
| S3. 높은 부하 (c=32) | 12.64 | **2528.57** | 355 | 388 | 10.91 | 11.04 | 2525 |
| S4. 문서 요약 (c=8) | 3.95 | 593.20 | 464 | 647 | 10.39 | 8.52 | 2011 |
| S5. 코드 생성 (c=8) | 0.91 | 906.92 | 398 | 428 | 8.43 | 8.45 | 8821 |

### MTP on (draft 1)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.89 | 178.46 | 209 | 219 | 4.54 | 7.26 | 1119 |
| S2. 일반 대화 (c=8) | 3.07 | 614.41 | 214 | 439 | 11.61 | 9.46 | 2663 |
| S3. 높은 부하 (c=32) | 6.88 | 1376.34 | 402 | 623 | 21.50 | 13.20 | 4771 |
| S4. 문서 요약 (c=8) | 3.74 | 560.37 | 274 | 680 | 11.99 | 9.77 | 2082 |
| S5. 코드 생성 (c=8) | 1.10 | 1100.16 | 209 | 434 | 6.97 | 9.69 | 7202 |

## 분석

### 6개 모델 중 throughput이 가장 높습니다

MTP off, concurrency 32(S3) 기준입니다.

| 모델 | 정밀도 | S3 출력 tok/s | S1 출력 tok/s |
|---|---|---|---|
| **Inkling-NVFP4** | **NVFP4 (4-bit)** | **2528.57** | 134.91 |
| GLM-5.2-FP8 | FP8 | 1733.38 | 99.59 |
| MiMo-V2.5-Pro-FP8 | FP8 | 1464.44 | 133.89 |
| K-EXAONE-2.0-FP8 | FP8 | 1242.82 | 99.20 |
| DeepSeek-V4-Pro-FP8 | FP8 | 1193.10 | 72.08 |
| Ring-2.6-1T-FP8 | FP8 | 649.94 | 71.71 |

2위의 1.46배입니다. NVFP4는 weight를 4-bit로 두므로 메모리 대역폭 요구가 FP8의
절반이고, B200의 FP4 텐서 코어가 이를 네이티브로 처리합니다. 배치가 찰수록 이
차이가 커집니다(S1에서는 MiMo와 비슷한데 S3에서 1.7배로 벌어집니다).

### tail latency가 안정적입니다 (MTP off 기준)

TTFT p95/p50 비율입니다.

| 시나리오 | 입력 | MTP off | MTP on |
|---|---|---|---|
| S1 | 200 | 1.0배 | 1.0배 |
| S2 | 200 | 1.1배 | 2.1배 |
| S3 (c=32) | 200 | 1.1배 | 1.6배 |
| S4 | 4,000 | **1.4배** | 2.5배 |
| S5 | 300 | 1.1배 | 2.1배 |

**긴 입력(S4)에서도 1.4배에 머무는 것이 특징입니다.** GLM-5.2는 5.9배, MiMo는
8.4배였습니다. chunked prefill의 계단 효과가 이 모델에서 작게 나타나는데, prefill
자체가 빨라 한 스텝에 처리되는 양이 많기 때문으로 보입니다.

### MTP는 draft 1에서도 concurrency 손해가 큽니다

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 사용자 | **+32.3%** | +29.2% (6.42 → 4.54) | 1.60 |
| S2. 일반 대화 (c=8) | -22.3% | -42.3% (8.16 → 11.61) | 0.82 |
| S3. 높은 부하 (c=32) | **-45.6%** | **-97.0%** (10.91 → 21.50) | 0.61 |
| S4. 문서 요약 (c=8) | -5.5% | -15.3% (10.39 → 11.99) | 0.82 |
| S5. 코드 생성 (c=8) | +21.3% | +17.3% (8.43 → 6.97) | 1.39 |

TPOT는 낮을수록 좋으므로 `+`가 빨라진 것입니다. throughput과 TPOT가 전 시나리오에서
같은 방향을 가리키므로 해석에 모호함이 없습니다.

**c=8부터 이미 손해로 돌아섭니다**(다른 모델은 대개 c=8에서 이득이거나 소폭 손해).
NVFP4의 decode가 원래 빠르기 때문에 MTP가 채워줄 유휴 자원이 적고, draft 연산이
곧바로 경쟁으로 작용합니다. S3에서 TPOT가 97% 느려지고 ITL/TPOT가 0.61까지
떨어집니다.

vLLM 0.26.0은 Inkling MTP에 draft 1만 허용합니다. 레시피가 draft 8을 지정하지만
`ValidationError: Inkling MTP currently supports exactly one speculative token`으로
거부됩니다. 레시피의 2.7배 주장은 draft 8 기준이라 이 수치와 직접 비교할 수 없습니다.

### TPOT와 ITL이 일치하면 추측 디코딩이 꺼진 것입니다

MTP off에서 TPOT 6.42ms와 ITL 6.41ms가 같습니다(S1). MTP on에서는 4.54 대 7.26ms로
1.60배 갈라집니다. 이 비율이 스텝당 실제 토큰 수이고, 설정이 실제로 적용됐는지
확인하는 데 씁니다.

### S4의 총 throughput에는 prefill 처리량이 포함됩니다

S4의 총 tok/s가 큰 것은 입력 160,000토큰을 처리한 prefill throughput이 합산된
값이기 때문입니다. 사용자 체감 생성 속도는 출력 tok/s(593.20)를 봐야 합니다.

## NVFP4 선택 근거

BF16 원본(`thinkingmachines/Inkling`)은 **1773.9 GiB**로 B200 8장 예산(1432 GiB)을
넘어 단일 노드에 들어가지 않습니다. NVFP4는 551.3 GiB입니다.

이것은 임시 우회가 아니라 공식 경로입니다. 레시피의 기본 `model_id` 자체가
`thinkingmachines/Inkling-NVFP4`이고 `vram_minimum_gb: 651`입니다. routed MoE expert
matmul만 4-bit(group size 16)이고 attention, norm, sconv, shared expert, router,
embedding, layer 0~1 dense MLP는 BF16으로 남습니다.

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

## 서버 기동 문제 2가지

### 1. uv 환경에 scipy가 필요합니다

가중치 로딩 중 worker process가 종료됩니다.

```
File ".../vllm/models/inkling/common/towers.py", line 100, in plan_out_scales
    from scipy.optimize import linear_sum_assignment
ModuleNotFoundError: No module named 'scipy'
```

Inkling은 네이티브 멀티모달이라 텍스트만 서빙해도 vision tower가 초기화되고,
그 안에서 `scipy.optimize.linear_sum_assignment`를 씁니다. vLLM 자체 의존성에는
없어서 pyproject.toml에 추가했습니다.

이미지별로 다릅니다: **AWS DLC 0.26.0에는 scipy 1.18.0이 있고,
`vllm/vllm-openai:nightly`에는 없습니다.**

### 2. `fmax()` 오류를 만난다면 (cutlass-dsl CUDA_VERSION 오보고)

```
TypeError: fmax() takes 2 positional arguments but 3 positional arguments
           (and 3 keyword-only arguments) were given
  → vllm/third_party/tml_fa4/utils.py:355
```

원인은 `cutlass.CUDA_VERSION` 오보고입니다. vLLM의 Inkling FA4 코드가 이 값으로 분기합니다.

```python
from cutlass import CUDA_VERSION
if CUDA_VERSION.major == 12 and CUDA_VERSION.minor == 9:
    # 구 API: 결과 타입을 첫 인자로 넘김
```

CUDA 13 환경인데 12.9로 보고되면 구 API 분기를 타고, 신 API의 `nvvm.fmax`에 인자
3개를 전달해 오류가 발생합니다.

**다만 이 저장소의 최종 측정은 4.7.0에서 완료됐고 해당 오류는 발생하지 않았습니다.** 당시와
지금 사이에 다른 패키지 버전이 바뀌었을 가능성이 있는데, 그 시점 로그가 남아 있지 않아
원인을 특정하지 못했습니다. `fmax()` 오류를 만나면 아래로 버전을 확인하고, 12.9가
나오면 `nvidia-cutlass-dsl==4.6.2`로 내리는 것이 우회책입니다.

```bash
CUDA_HOME=.../nvidia/cu13 .venv/bin/python -c "
from cutlass import CUDA_VERSION; print(CUDA_VERSION)"
# DSLCudaVersion(major=13, minor=3)  ← 13.3이어야 정상
```

자세한 내용: [troubleshooting/uv-native-setup-b200.md](../../troubleshooting/uv-native-setup-b200.md)

## 재현 방법

```bash
python3 -m runner bench inkling-nvfp4 --spec off
python3 -m runner bench inkling-nvfp4 --spec on
python3 -m runner compare models/inkling-nvfp4/bench-results-spec-off \
                          models/inkling-nvfp4/bench-results-spec-on \
                          --label-a "spec off" --label-b "spec on"
```

## 측정하지 않은 것 (한계)

1. **draft 8**: vLLM 0.26.0이 Inkling MTP에 draft 1만 허용해서 측정하지 못했습니다.
   레시피의 2.7배 주장은 draft 8 기준이므로 이 저장소 수치와 직접 비교할 수 없습니다.
   vLLM이 다중 draft를 지원하면 재측정해야 합니다.
2. **멀티모달 입력**: 텍스트만 측정했습니다. image/audio 경로는 미측정이고,
   audio는 `vllm[audio]` extras가 추가로 필요합니다.
3. **1M 컨텍스트**: 모델은 1M을 지원하지만 131072로 측정했습니다.
4. **BF16 원본과의 품질 비교**: NVFP4 양자화로 인한 정확도 손실을 측정하지
   않았습니다. `17*19` 수준의 정답 확인만 했습니다.
5. **Docker 경로 성능**: 기동과 정답 검증만 했습니다(AWS DLC 0.26.0).
6. **nightly 이미지**: 레시피가 `nightly_required: true`로 표시하지만 0.26.0
   stable로 동작함을 확인했습니다. 두 이미지 간 성능 차이는 모릅니다.
7. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: 다른 모델과 같은 한계입니다.

## 참고 링크

- [vLLM Inkling recipe](https://recipes.vllm.ai/thinkingmachines/Inkling)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/thinkingmachines/Inkling.yaml)
- [thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4)
- [GLM-5.2](../glm-5.2-fp8/benchmark.md), [V4-Pro](../deepseek-v4-pro-fp8/benchmark.md), [MiMo](../mimo-2.5-pro-fp8/benchmark.md), [Ring](../ring-2.6-1t-fp8/benchmark.md)
