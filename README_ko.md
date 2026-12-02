[English](README.md) | 한국어

# Frontier MoE 서빙 벤치마크

2026년 12월 2일, NVIDIA B200 8장에서 vLLM으로 MoE 모델 12개를 실행했습니다. 요청 **5,250건이 모두 성공**했고 **150만 토큰**을 생성했습니다. [5개 시나리오 측정 결과](reports/2026-12-02-b200.md)

## 12월 모델 12개 비교

추측 디코딩을 끄고 측정한 서버 전체 출력 처리량입니다. 단위는 초당 출력 토큰(tok/s)입니다.

- **S1, S2, S3**는 입력과 출력이 각 200토큰이고, 동시 요청은 각각 1개, 8개, 32개입니다.
- **S4, S5**는 동시 요청 8개입니다. S4는 입력 4,000토큰에 출력 150토큰, S5는 입력 300토큰에 출력 1,000토큰입니다.

| 모델 | S1 단일 | S2 대화 | S3 고부하 | S4 긴 입력 | S5 긴 출력 |
|---|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README_ko.md) | 98.0 | 647.4 | 1,858.7 | 523.8 | 665.7 |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README_ko.md) | 254.5 | 1,461.0 | 3,818.3 | 1,100.1 | 1,485.7 |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README_ko.md) | 271.3 | 1,437.1 | 3,587.3 | 1,110.8 | 1,500.0 |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README_ko.md) | 129.1 | 709.2 | 1,900.5 | 477.6 | 747.9 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README_ko.md) | 91.2 | 630.9 | 1,941.5 | 454.6 | 638.3 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README_ko.md) | 151.2 | 764.5 | 1,980.1 | 494.1 | 796.3 |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README_ko.md) | 83.7 | 414.0 | 790.8 | 272.0 | 464.9 |
| [Inkling-NVFP4](models/inkling-nvfp4/README_ko.md) | 171.3 | 1,001.3 | 2,869.4 | 702.7 | 998.2 |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README_ko.md) | 173.0 | 848.6 | 2,081.0 | 548.8 | 976.6 |
| [A.X-K2-FP8](models/ax-k2-fp8/README_ko.md) | 53.6 | 295.8 | 992.2 | 164.2 | 331.9 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README_ko.md) | 84.4 | 469.1 | 1,305.8 | 243.0 | 501.6 |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README_ko.md) | 175.6 | 966.0 | 2,699.9 | 704.1 | 1,070.6 |

K-EXAONE-2.0-FP8의 S4 처리량은 첫 실행에서 243.0 tok/s, 서버를 다시 띄워 같은 조건으로 측정했을 때 379.4 tok/s였습니다. [두 실행의 결과](reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)

### 신규 모델 3개에서 DSpark를 켠 결과

DSpark는 다음 토큰 몇 개를 미리 예측하고 모델이 한 번에 확인하는 방식입니다. 마지막 열은 동시 요청 32개에서 DSpark를 껐을 때와 비교한 처리량 변화입니다.

| 모델 | S1 단일 | S2 대화 | S3 고부하 | S4 긴 입력 | S5 긴 출력 | S3 변화 |
|---|---:|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README_ko.md) | 201.4 | 1,023.7 | 2,482.3 | 741.7 | 1,280.0 | +33.6% |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README_ko.md) | 404.8 | 1,936.0 | 4,158.1 | 1,372.8 | 2,294.0 | +8.9% |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README_ko.md) | 359.6 | 1,398.6 | 3,254.5 | 1,122.2 | 1,691.9 | -9.3% |

DeepSeek는 동시 요청 32개에서 DSpark를 켜면 처리량이 8.9% 늘었고, 첫 토큰 지연 p95는 189.4 ms에서 1,345.3 ms로 늘었습니다.

## 8월 기존 모델 9개 결과

같은 다섯 시나리오의 출력 처리량(tok/s)을 정수로 반올림했습니다. 각 칸은 MTP를 끈 값 / 켠 값 순서입니다. Ring과 A.X-K2는 끈 값만 있습니다. 8월과 12월은 vLLM 버전과 문맥 한도가 다릅니다. [8월 설정과 지연 시간](reports/2026-08-b200.md)

| 모델 | S1 단일 | S2 대화 | S3 고부하 | S4 긴 입력 | S5 긴 출력 |
|---|---:|---:|---:|---:|---:|
| [GLM-5.2-FP8](models/glm-5.2-fp8/benchmark.md) | 100 / 208 | 570 / 394 | 1,733 / 408 | 267 / 402 | 633 / 930 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/benchmark.md) | 72 / 113 | 441 / 315 | 1,193 / 549 | 234 / 277 | 468 / 489 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/benchmark.md) | 134 / 160 | 657 / 559 | 1,464 / 922 | 298 / 531 | 700 / 873 |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/benchmark.md) | 72 | 353 | 650 | 239 | 403 |
| [Inkling-NVFP4](models/inkling-nvfp4/benchmark.md) | 135 / 178 | 791 / 614 | 2,529 / 1,376 | 593 / 560 | 907 / 1,100 |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/benchmark.md) | 152 / 258 | 744 / 793 | 1,248 / 1,083 | 553 / 658 | 940 / 1,876 |
| [A.X-K2-FP8](models/ax-k2-fp8/benchmark.md) | 79 | 423 | 1,263 | 300 | 503 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/benchmark.md) | 99 / 88 | 511 / 411 | 1,243 / 1,097 | 417 / 333 | 587 / 432 |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/benchmark.md) | 150 / 147 | 824 / 668 | 2,075 / 1,480 | 613 / 596 | 896 / 960 |

## 시작하기

B200 8장이 있는 Linux amd64 노드에 Docker와 NVIDIA Container Toolkit이 필요합니다. 저장소 루트에서 실행합니다. 가중치 기본 경로는 `/opt/dlami/nvme/models`입니다.

**DeepSeek 서빙**

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

**벤치마크**는 자체 서버를 띄웁니다. 위 서버가 실행 중이면 `Ctrl+C`로 종료한 뒤 두 설정을 차례로 측정합니다.

```bash
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec off
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec on
python3 -m runner overview --current
```

- 서빙 주소는 `http://127.0.0.1:8000/v1`입니다. 모델마다 GPU 8장을 사용하며, 벤치마크가 끝나면 컨테이너가 종료됩니다.
- `python3 -m runner list`로 모델 키를 확인합니다. 다운로드한 기존 모델도 `python3 -m runner current bench <모델 키> --spec off`로 측정할 수 있습니다.
- 신규 모델 결과는 `models/<모델 키>/bench-results-spec-{off,on}/`, 기존 모델의 12월 결과는 `models/<모델 키>/bench-results-current-spec-off/`에 저장됩니다.

## 실행 환경과 가이드

- **12월 환경**은 TP8, 문맥 한도 16,384토큰, 최대 동시 시퀀스 32개입니다. 기본 엔진은 vLLM 0.34.0입니다. Ergo는 Amazon FMR 전용 빌드, Inkling 두 모델은 0.35 계열 nightly를 사용했습니다. [이미지와 의존성](reports/2026-12-02-environment.json)
- **GPU 메모리**는 다운로드 전에 `python3 -m runner estimate <모델 URL>`로 확인할 수 있습니다. [메모리 계산 방법](guides/hbm-budget-estimation.md)
- **기동 오류와 패치**는 모델별 검증 요약에서 찾을 수 있습니다. [검증 요약](SUMMARY.md)

## 라이선스

코드, 문서, 측정 결과에는 [MIT 라이선스](LICENSE)가 적용됩니다. 체크포인트는 배포처의 라이선스를 따릅니다. 이 저장소에는 저자가 직접 측정한 결과를 담았습니다.
