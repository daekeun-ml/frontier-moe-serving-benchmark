[English](README.md) | 한국어

# Frontier MoE 서빙 벤치마크

2026년 12월 2일, NVIDIA B200 8장에서 vLLM으로 MoE 모델 12개를 실행했습니다. 요청 **5,250건이 모두 성공**했고 **150만 토큰**을 생성했습니다. [5개 시나리오 측정 결과](reports/2026-12-02-b200.md)

## 신규 모델의 DSpark 성능

DSpark는 다음 토큰 몇 개를 미리 예측하고 모델이 한 번에 확인하는 방식입니다. 아래는 입력과 출력 각 200토큰에서 측정한 서버 전체 출력 처리량(tok/s)입니다.

| 모델 및 실행 안내 | 동시 요청 1개, 끔 → 켬 | 동시 요청 32개, 끔 → 켬 | 32개에서 변화 |
|---|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README_ko.md) | 98.0 → 201.4 | 1,858.7 → 2,482.3 | +33.6% |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README_ko.md) | 254.5 → 404.8 | 3,818.3 → 4,158.1 | +8.9% |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README_ko.md) | 271.3 → 359.6 | 3,587.3 → 3,254.5 | -9.3% |

- **DeepSeek**은 동시 요청 32개에서 처리량이 가장 높았습니다. DSpark를 켰을 때 첫 토큰 지연 p95는 189.4 ms에서 1,345.3 ms로 늘었습니다.
- **기존 체크포인트 9개**는 추측 디코딩을 끄고 같은 5개 시나리오로 재측정했습니다. [기존 모델 결과](reports/2026-12-02-b200.md#기존-모델-9개)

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

## 측정 환경과 이전 결과

- **12월 환경**은 TP8, 문맥 한도 16,384토큰, 최대 동시 시퀀스 32개입니다. 기본 엔진은 vLLM 0.34.0입니다. Ergo는 Amazon FMR 전용 빌드, Inkling 두 모델은 0.35 계열 nightly를 사용했습니다. [이미지와 의존성](reports/2026-12-02-environment.json)
- **8월 측정**은 4월부터 7월 사이에 공개된 9개 체크포인트가 대상입니다. MTP를 지원하는 7개는 켠 경우와 끈 경우를 모두 측정했습니다. [8월 처리량과 지연](reports/2026-08-b200.md)
- **GPU 메모리**는 다운로드 전에 `python3 -m runner estimate <모델 URL>`로 확인할 수 있습니다. [메모리 계산 방법](guides/hbm-budget-estimation.md)
- **기동 오류와 패치**는 모델별 검증 요약에서 찾을 수 있습니다. [검증 요약](SUMMARY.md)

## 라이선스

코드, 문서, 측정 결과에는 [MIT 라이선스](LICENSE)가 적용됩니다. 체크포인트는 배포처의 라이선스를 따릅니다. 이 저장소에는 저자가 직접 측정한 결과를 담았습니다.
