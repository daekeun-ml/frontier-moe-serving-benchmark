# A.X-K2-FP8 (688B-A33B) 서빙 벤치마크

> **요약**: SK Telecom의 688B / 33B active MoE입니다. upstream vLLM에 없는 모델이라
> SKT 포크의 지원분을 0.26.0에 이식해서 다른 8개와 같은 엔진에서 측정했습니다
> (이식 상세: [axk2-vllm-backport.md](../../troubleshooting/axk2-vllm-backport.md)).
> throughput은 9개 중 중간 수준이고 latency는 안정적입니다(TPOT p50/p95 차이 0.1~25%).
> 특징은 KV 예산이 972,672 토큰으로 작다는 것인데, MLA인데도 sparse attention
> indexer가 KV를 더 쓰기 때문입니다. MTP는 없습니다(`num_nextn_predict_layers=0`).

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `max-model-len 131072`, `max-num-seqs 32`
구성에서 실측했습니다. 서빙 구성과 플래그 근거는 [uv/serve.sh](uv/serve.sh)에
항목별로 적어두었습니다.

측정 일자 2026-08-10, uv 네이티브 경로, `--no-enable-prefix-caching`, 시나리오마다
폐기용 워밍업 런 선행.

> ⚠️ **이 모델은 upstream vLLM 0.26.0에 A.X K2 지원을 이식한 환경에서 측정했습니다.**
> 모델 카드는 SKT 포크(upstream v0.23.0 기반)를 안내하지만, 그대로 쓰면 이 저장소의
> 다른 모델과 엔진이 3개 릴리스 달라져 비교가 불가능합니다. 이식은 신규 파일 2개와
> 등록 6줄이고 기존 코드 수정이 없어(삭제 0줄), 0.26.0에 없는 심볼도 0개입니다.
> vLLM과 torch 버전은 다른 7개 모델과 같습니다(0.26.0 / 2.11.0+cu130).

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 모델 개요

| 항목 | 값 |
|---|---|
| 파라미터 | 688B total / 33B active |
| 레이어 | 61 (1 dense + 60 MoE) |
| expert | 256 routed + 1 shared, top-8 |
| attention | MLA + Sparse Gated Attention (`index_topk` 2048), Gated Norm |
| 정밀도 | block-scaled FP8 e4m3 [128,128], **native FP8 학습** (MXFP8) |
| 가중치 | 646.7 GiB (346 shards) |
| 컨텍스트 | 262144 (128K 학습 + YaRN factor 2.0) |
| MTP | 없음 (`num_nextn_predict_layers=0`) |
| 라이선스 | Apache-2.0 |

사후 양자화가 아니라 처음부터 FP8로 학습된 체크포인트입니다. 그래서 FP8 변형과
BF16 원본이 따로 있지 않고 이것이 단일 배포본입니다.

## 결과

KV 캐시 972,672 토큰입니다(MTP가 없어 단일 구성).

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.40 | 79.07 | 199 | 226 | 11.69 | 11.68 | 2525 |
| S2. 일반 대화 (c=8) | 2.12 | 423.13 | 705 | 858 | 15.31 | 15.32 | 3796 |
| S3. 높은 부하 (c=32) | 6.32 | 1263.46 | 403 | 436 | 23.38 | 23.54 | 5071 |
| S4. 문서 요약 (c=8) | 2.00 | 299.65 | 1027 | 1465 | 19.90 | 16.01 | 3994 |
| S5. 코드 생성 (c=8) | 0.50 | 503.06 | 377 | 417 | 15.53 | 15.50 | 15884 |

## 분석

### KV 예산이 작습니다 (MLA인데도)

MLA는 보통 KV를 크게 절약합니다. 같은 MLA 계열인 GLM-5.2가 1,594,304 토큰,
Ring-2.6이 3,609,152 토큰인데 A.X K2는 972,672 토큰입니다.

| 구성 요소 | GPU당 |
|---|---|
| 가중치 | 80.84 GiB |
| non-torch (통신 버퍼 등) | 2.94 GiB |
| peak activation | 4.33 GiB |
| **KV 캐시** | **70.95 GiB** |
| 합계 (util 0.9 목표 160.51 GiB) | 159.06 GiB |

KV 70.95 GiB로 972,672 토큰이니 **토큰당 78,322 바이트**입니다. MLA latent만
계산하면(`kv_lora_rank` 512 + `qk_rope_head_dim` 64 = 576, BF16, 61 layer)
70,272 바이트이므로, 차이 8,050 바이트를 sparse attention indexer가 씁니다.

실용적으로는 `max-model-len 131072`에서 동시 요청 7.42개분입니다. 이 저장소의
다른 모델들보다 여유가 적으므로, 긴 컨텍스트와 높은 concurrency를 동시에 요구하면
`max-model-len`을 낮추거나 `gpu-memory-utilization`을 올려야 합니다.

### latency가 안정적입니다

TPOT의 p50과 p95 차이가 작습니다. S1은 11.69 vs 11.70으로 사실상 동일하고,
S3(c=32)도 23.38 vs 23.47입니다. 부하가 올라가도 토큰 간격이 균일합니다.

TTFT도 p95/p50 배율이 1.1~1.4배로 낮습니다. 이 저장소 다른 모델들의 긴 입력
시나리오에서 흔히 나타나는 큰 tail이 없습니다.

### 다른 모델과 비교 (MTP off 기준)

| 모델 | 가중치 | KV 토큰 | S1 | S3 | S5 |
|---|---|---|---|---|---|
| Inkling-NVFP4 | 551.3 GiB | 2,102,897 | 135 | 2529 | 907 |
| K-EXAONE-NVFP4 | 490.2 GiB | 14,644,519 | 150 | 2075 | 896 |
| Nemotron-BF16 | 1044.1 GiB | 6,626,846 | 152 | 1248 | 940 |
| GLM-5.2-FP8 | 703.7 GiB | 1,594,304 | 100 | 1733 | 633 |
| MiMo-2.5-Pro-FP8 | 962.4 GiB | 7,030,052 | 134 | 1464 | 700 |
| **A.X-K2-FP8** | **646.7 GiB** | **972,672** | **79** | **1263** | **503** |
| K-EXAONE-FP8 | 700.4 GiB | 5,080,534 | 99 | 1243 | 587 |
| DeepSeek-V4-Pro-FP8 | 805.3 GiB | 733,682 | 72 | 1193 | 468 |
| Ring-2.6-1T-FP8 | 970.3 GiB | 3,609,152 | 72 | 650 | 403 |

throughput은 9개 중 중간 수준입니다. active 파라미터가 33B로 이 목록에서 가장 작은데도
S1이 79 tok/s인 것은 sparse attention indexer와 출력 게이트가 연산을 더 쓰기 때문으로
보입니다. 다만 어느 쪽이 얼마를 차지하는지는 따로 재지 않았습니다.

### MTP 항목이 없습니다

config의 `num_nextn_predict_layers=0`입니다. 추측 디코딩 경로가 아예 없어서
spec on/off 비교 대상이 아닙니다. 요약 표의 ITL/TPOT가 1.00인 것은 MTP를 켰는데
동작하지 않은 것이 아니라, 애초에 draft 모듈이 없다는 뜻입니다.

Ring-2.6-1T도 같은 이유로 단일 구성입니다.

### 첫 측정은 warmup 결과로 제외합니다

첫 회차에서 S2의 TTFT p95/p50이 19.3배, S4가 2.9배로 벌어졌습니다. 원인은
sparse MLA 커널 일부가 `flashinfer-jit-cache`에 없어 런타임에 NVIDIA 서버에서
cubin을 받아오는 것입니다.

```
flashinfer.jit: Fetching .../fmhaSm100fKernel_...HQk576HV512...TokenSparse....cubin
```

같은 구성으로 2회 측정해 확인했습니다.

| 시나리오 | 1회 tok/s | 2회 tok/s | 1회 TPOT | 2회 TPOT | 1회 배율 | 2회 배율 |
|---|---|---|---|---|---|---|
| S1 | 79.70 | 79.07 | 11.67 | 11.69 | 1.0x | 1.1x |
| S2 | 388.97 | 423.13 | 15.21 | 15.31 | **19.3x** | 1.2x |
| S3 | 1265.09 | 1263.46 | 23.47 | 23.38 | 1.1x | 1.1x |
| S4 | 190.41 | 299.65 | 22.29 | 19.90 | 2.9x | 1.4x |
| S5 | 504.57 | 503.06 | 15.48 | 15.53 | 1.1x | 1.1x |

**TPOT는 전 시나리오에서 0.2~0.7% 일치합니다.** 토큰 생성 속도 자체는 흔들리지
않았고 첫 토큰만 지연됐습니다. kernel cache가 채워진 뒤에는 이 지연이 사라지므로
이 문서에는 2회차 수치를 사용했습니다. `~/.cache/flashinfer`와 `VLLM_CACHE_ROOT`는
영구 저장소에 두는 편이 좋습니다.

## 서빙 구성

카드가 지정한 파서 두 개를 그대로 씁니다.

```bash
--tool-call-parser hermes
--reasoning-parser deepseek_v3
```

`deepseek_v3`를 쓰는 이유는 카드가 명시합니다. 요청의 `chat_template_kwargs`에서
`enable_thinking`을 읽어 요청 단위로 판정합니다. `deepseek_r1`은 non-thinking 응답
전체를 reasoning으로 분류합니다.

thinking 모드는 정답 검증에서 확인했습니다. 같은 질문에 기본 4토큰, `enable_thinking=true`로
269토큰이 나옵니다.

실측에서 확인한 주의점이 하나 있습니다. **`enable_thinking`은 분명히 반영되는데도
`reasoning_content`가 항상 채워지지는 않습니다.** chat template이 프롬프트 끝에 `<think>`를 미리 붙이는 구조라
모델이 추론을 쓰고 `</think>`로 닫으면 분리되고, 바로 답변부터 쓰면 분리되지 않습니다.

| 확인한 것 | 결과 |
|---|---|
| 프롬프트 렌더링 | `enable_thinking=true`는 `<think>`로, false는 `</think>`로 끝남 (`/tokenize`로 확인) |
| 토큰 수 차이 | 같은 질문에 129(false) 대 318(true) |
| 파서 동작 | `</think>`가 있는 출력을 주면 정확히 분리 (직접 호출로 확인) |
| chat API 응답 | `</think>`가 없는 경우가 있어 `reasoning_content`가 비어 옴 |

parser나 이식의 문제가 아니라 모델이 `</think>`를 항상 출력하지 않기 때문입니다. client는
`reasoning_content`가 없을 때도 동작하도록 구현해야 합니다
([client_example.py](client_example.py)가 그렇게 되어 있습니다).

MoE 백엔드는 `deep_gemm`으로 고정합니다. 블록 스케일 FP8이고, auto가 고르는
`flashinfer_trtllm`이 FP8 block scale MoE에서 깨지는 사례를 K-EXAONE에서 관측했습니다.

## 참고

- [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) (모델 카드)
- [SKT-AI/A.X-K2](https://github.com/SKT-AI/A.X-K2) (운영 상세)
- [A.X K2 Technical Report](https://github.com/SKT-AI/A.X-K2/blob/main/A_X_K2_Tech_Report.pdf)
- 이식 상세: [axk2-vllm-backport.md](../../troubleshooting/axk2-vllm-backport.md)
