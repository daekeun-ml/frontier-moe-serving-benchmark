# K-EXAONE-2.0-FP8 (750B-A37B) 서빙 벤치마크

> **요약**: 750B / 37B active MoE의 FP8 변형입니다. MTP off 기준 S3 throughput은
> 1,242.82 tok/s이고 KV 캐시는 5,080,534 토큰입니다. 이 저장소에서 유일하게 MTP가
> 작동하지 않는 사례이므로(acceptance rate 0.0%, ITL/TPOT 1.00, 전 시나리오 -11~-27%)
> MTP 비활성화를 권장합니다.
> 주의할 점은 이 모델만 vLLM nightly + torch 2.13에서 측정했다는 것이고, 다른 6개
> 모델과 수치를 직접 비교할 수 없습니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `max-model-len 131072`, `max-num-seqs 32`
구성에서 실측했습니다. 서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에
항목별로 적어두었습니다.

측정 일자 2026-08-09, uv 네이티브 경로, `--no-enable-prefix-caching`, 시나리오마다
폐기용 워밍업 런 선행.

> ⚠️ **이 모델만 vLLM nightly(0.26.1rc1.dev523) + torch 2.13입니다.**
> 다른 6개 모델은 vLLM 0.26.0 + torch 2.11입니다. K-EXAONE config의
> `architectures`가 `ExaoneMoeForCausalLM`(소문자 e)인데 stable 0.26.0은 대문자 E로
> 등록해서 모델 해석에 실패합니다. **따라서 이 문서의 수치를 다른 모델과 직접
> 비교하지 마세요.** 같은 하드웨어이지만 vLLM과 torch 버전이 다릅니다.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

KV 캐시는 MTP off에서 5,080,534, on에서 5,028,916 토큰입니다(차이 1%).

### MTP off

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.50 | 99.20 | 177 | 182 | 9.24 | 9.22 | 2016 |
| S2. 일반 대화 (c=8) | 2.55 | 510.67 | 502 | 542 | 13.21 | 13.19 | 3131 |
| S3. 높은 부하 (c=32) | 6.21 | 1242.82 | 348 | 419 | 24.05 | 24.17 | 5140 |
| S4. 문서 요약 (c=8) | 2.78 | 416.75 | 595 | 841 | 15.24 | 13.17 | 2866 |
| S5. 코드 생성 (c=8) | 0.59 | 586.86 | 330 | 382 | 13.30 | 13.30 | 13628 |

### MTP on (draft 1)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.44 | 87.99 | 180 | 184 | 10.51 | 10.48 | 2272 |
| S2. 일반 대화 (c=8) | 2.06 | 411.07 | 345 | 396 | 17.80 | 17.82 | 3888 |
| S3. 높은 부하 (c=32) | 5.48 | 1096.77 | 355 | 418 | 27.46 | 27.57 | 5817 |
| S4. 문서 요약 (c=8) | 2.22 | 333.21 | 471 | 852 | 20.95 | 17.92 | 3594 |
| S5. 코드 생성 (c=8) | 0.43 | 431.57 | 503 | 551 | 18.07 | 18.07 | 18514 |

## 분석

### MTP가 실제로 작동하지 않습니다 (이 저장소의 유일한 사례)

**전 시나리오에서 손해입니다.** 다른 5개 모델은 최소한 단일 요청에서는 이득이
나는데 이 모델만 예외입니다.

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 사용자 | **-11.3%** | -13.7% (9.24 → 10.51) | 1.00 |
| S2. 일반 대화 (c=8) | -19.5% | -34.7% (13.21 → 17.80) | 1.00 |
| S3. 높은 부하 (c=32) | -11.8% | -14.2% (24.05 → 27.46) | 1.00 |
| S4. 문서 요약 (c=8) | -20.0% | -37.5% (15.24 → 20.95) | 0.86 |
| S5. 코드 생성 (c=8) | -26.5% | -35.9% (13.30 → 18.07) | 1.00 |

TPOT는 낮을수록 좋으므로 `-`가 느려진 것입니다.

**ITL/TPOT가 1.00입니다.** 이 값은 한 스텝에서 나오는 실제 토큰 수인데, 1.00이면
스텝당 1토큰이라 추측 디코딩이 전혀 기여하지 않았다는 뜻입니다. 작동하는 모델과
비교하면 차이가 분명합니다.

| 모델 | draft | ITL/TPOT | MTP 작동 |
|---|---|---|---|
| Nemotron-3-Ultra-BF16 | 5 | 4.15 | O |
| GLM-5.2-FP8 | 5 | 2.81 | O |
| DeepSeek-V4-Pro-FP8 | 2 | 1.86 | O |
| MiMo-V2.5-Pro-FP8 | 1 | 1.67 | O |
| Inkling-NVFP4 | 1 | 1.60 | O |
| **K-EXAONE-2.0-FP8** | 1 | **1.00** | **X** |

서버 로그도 같은 결론을 냅니다. `Draft acceptance rate: 0.0%`와
`acceptance length: 1.00`이 관측 구간 39회 전부 동일하게 기록됩니다.

따라서 위 표의 성능 저하는 다른 이득과 맞바꾼 결과가 아니라 **추가 연산 overhead**입니다. draft를
만들고 검증하는 연산만 추가되고 채택되는 토큰이 없습니다.

**이 체크포인트에서는 MTP를 비활성화하는 편이 유리합니다.**

### 설정은 정상 적용됐습니다

작동하지 않는 이유가 설정 누락은 아닙니다. 서버 로그에서 확인한 것들입니다.

```
Resolved architecture: ExaoneMoeMTP
speculative_config=SpeculativeConfig(method='mtp', num_spec_tokens=1)
Overriding draft model max model len from 262144 to 131072
```

- MTP 모듈이 해석되고 로드됩니다
- `num_spec_tokens=1`이 전달됩니다
- 가중치 누락(`missing`/`not initialized`) 경고가 0건입니다
- 일부러 예측하기 쉬운 프롬프트("1부터 20까지 순서대로 세어봐")를 줘도 0%입니다

### 같은 모델의 NVFP4 변형에서는 작동합니다

원인 규명에 결정적인 단서입니다. **같은 vLLM, 같은 MTP layer 1개인데 NVFP4에서는
채택이 됩니다.**

| 변형 | acceptance rate | acceptance length | ITL/TPOT (S1) |
|---|---|---|---|
| **FP8** | **0.0%** (관측 39회 전부) | 1.00 | 1.00 |
| NVFP4 | 38.9-51.8% | 1.39-1.56 | 1.53 |

vLLM 구현이나 설정 문제가 아니라 **FP8 체크포인트의 MTP 헤드 쪽 문제**라는 뜻입니다.
두 변형은 같은 BF16 원본에서 각각 양자화된 것이므로, FP8 변환 과정에서 MTP 헤드
가중치가 손상됐을 가능성이 있습니다.

확정하려면 두 체크포인트의 `mtp.layers.0` 텐서를 직접 대조하고 draft 헤드의 출력
로짓을 비교해야 합니다. 이 저장소에서는 하지 않았습니다.

자세한 NVFP4 측정은 [NVFP4 benchmark.md](../k-exaone-2.0-nvfp4/benchmark.md)에
있습니다.

### README의 draft 4는 이 체크포인트와 맞지 않습니다

모델 README는 `num_speculative_tokens: 4`를 지정하지만 체크포인트에는 MTP layer가
1개뿐입니다(`config.json`의 `num_nextn_predict_layers: 1`, 텐서도 `mtp.layers.0`
하나). draft 4로 측정했을 때가 더 나빴습니다.

| 시나리오 | draft 4 | draft 1 |
|---|---|---|
| S1 | -21.6% | -11.3% |
| S5 | -25.1% | -26.5% |

둘 다 손해지만 draft 4의 손실이 S1에서 2배입니다. 이 체크포인트의 config는
`num_nextn_predict_layers: 1`이고 텐서도 `mtp.layers.0` 하나인데, vLLM이 layer 1개로 draft 4개를
어떻게 처리하는지는 확인하지 않았습니다. draft 수를 바꿨을 때 수치가 달라졌다는 관측만 확실합니다.

### MTP off 기준 S3 throughput은 1,243 tok/s입니다

MTP를 끈 상태의 절대 성능은 나쁘지 않습니다. 다만 vLLM 버전이 달라 아래 비교는
참고용입니다.

| 모델 | S3 (c=32) tok/s | KV 캐시 | vLLM |
|---|---|---|---|
| Inkling-NVFP4 | 2529 | 2,102,897 | 0.26.0 |
| GLM-5.2-FP8 | 1733 | 1,594,304 | 0.26.0 |
| MiMo-V2.5-Pro-FP8 | 1464 | 7,030,052 | 0.26.0 |
| **K-EXAONE-2.0-FP8** | **1243** | **5,080,534** | 0.26.1rc1.dev |
| DeepSeek-V4-Pro-FP8 | 1193 | 733,682 | 0.26.0 |

KV 5.08M 토큰은 MiMo(1M 컨텍스트)에 이어 두 번째입니다. `max-model-len`이 131072인데
이만큼 확보되는 것은 FP8 가중치가 700 GiB로 절반만 쓰기 때문입니다.

### TTFT 변동이 작습니다

TTFT p95/p50 비율입니다.

| 시나리오 | 입력 | MTP off | MTP on |
|---|---|---|---|
| S1 | 200 | 1.0배 | 1.0배 |
| S2 | 200 | 1.1배 | 1.1배 |
| S3 (c=32) | 200 | 1.2배 | 1.2배 |
| S4 | 4,000 | **1.4배** | 1.8배 |
| S5 | 300 | 1.2배 | 1.1배 |

긴 입력(S4)에서도 1.4배에 머무릅니다. GLM-5.2는 5.9배, MiMo는 8.4배였습니다.
chunked prefill의 계단 효과가 작게 나타납니다.

## FP8 선택 근거

4가지 변형 중 FP8을 골랐습니다. B200 8장 = 1432.5 GiB 기준 계산입니다.

| 변형 | weights | 총메모리 대비 | util 0.90 시 KV 여유 |
|---|---|---|---|
| BF16 | 1395.8 GiB | 97.4% | -106.6 GiB (가중치조차 안 들어감) |
| DSpark | 1399.5 GiB | 97.7% | -110.3 GiB (vLLM 미지원) |
| **FP8** | **700.4 GiB** | **48.9%** | **+588.8 GiB** |
| NVFP4 | 490.2 GiB | 34.2% | +799.0 GiB ([함께 측정](../k-exaone-2.0-nvfp4/)) |

BF16은 util을 0.99로 올려도 KV에 22 GiB만 남아 activation과 CUDA 그래프를 감당할 수
없습니다. 모델 README도 BF16을 H200 16장(2노드, 2256 GiB) 기준으로 안내합니다.
DSpark는 README가 명시합니다: "Currently, serving K-EXAONE 2.0 with DSpark is not
supported on vLLM."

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
python3 -m runner bench k-exaone-2.0-fp8 --spec off
python3 -m runner bench k-exaone-2.0-fp8 --spec on
python3 -m runner compare models/k-exaone-2.0-fp8/bench-results-spec-off \
                          models/k-exaone-2.0-fp8/bench-results-spec-on \
                          --label-a "spec off" --label-b "spec on"
```

## 서버 기동 문제 2가지

### 1. `--moe-backend auto`가 선택한 kernel에서 오류가 발생합니다

```
ValueError: gemm1_alpha, gemm1_beta, and gemm1_clamp_limit are only supported
for Fp8QuantizationType.MxFp8 in FP8 block scale MoE
```

`auto`가 `flashinfer_trtllm`을 선택하는데, 그 커널이 K-EXAONE의 swiglu 활성화
파라미터를 받지 못합니다. 이 체크포인트는 블록 스케일 FP8(`weight_block_size`
[128,128])이므로 `--moe-backend deep_gemm`으로 고정했습니다.

### 2. B200 생성 붕괴 경고

README가 SGLang 항목에서 경고합니다: "If you are using NVIDIA B200 GPUs, please add
`--disable-prefill-cuda-graph` to prevent issues with model generation collapse."

vLLM에는 같은 이름의 옵션이 없습니다. 대응하는 것은 `cudagraph_mode`로 prefill
그래프를 빼는 것이라 기본값을 `FULL_DECODE_ONLY`로 두었습니다(decode만 그래프로
캡처, prefill은 eager). 이 설정으로 정답 검증(`17*19=323`)과 tool calling이 모두
통과합니다.

## 측정하지 않은 것 (한계)

1. **MTP 미작동의 근본 원인**: NVFP4 변형에서는 작동하므로 FP8 체크포인트 쪽
   문제로 좁혀졌지만, 두 변형의 `mtp.layers.0` 텐서를 직접 대조하지는 않았습니다.
2. **`cudagraph_mode` 대안**: `FULL_AND_PIECEWISE`로 바꿨을 때 성능이 어떻게
   달라지는지, 그리고 생성 붕괴가 실제로 재현되는지 확인하지 않았습니다.
3. **다른 6개 모델과의 공정 비교**: vLLM 버전이 달라 불가능합니다. 통일하려면
   6개를 nightly로 재측정해야 합니다.
4. **262144 컨텍스트**: 모델은 262144를 지원하지만 131072로 측정했습니다
   (다른 모델과 조건을 맞추기 위해).
5. **Docker 경로 성능**: 기동과 정답 검증만 했고 벤치마크는 uv에서만 측정했습니다.
6. **`preserve_thinking` 멀티턴**: 이 모델 고유 옵션인데 성능 영향을 측정하지
   않았습니다([client_example.py](client_example.py)에 사용법만 있습니다).

## 참고 링크

- [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B): 모델 README
- [K-EXAONE-2.0-750B-A37B-FP8](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8): 이 문서가 측정한 체크포인트
- [NVFP4 변형 벤치마크](../k-exaone-2.0-nvfp4/benchmark.md)
- [benchmark-integrity.md](../../troubleshooting/benchmark-integrity.md): 측정 신뢰성 확보 방법
