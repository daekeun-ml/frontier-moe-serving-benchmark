# B200 검증 요약

## 12월 측정

B200 8장에서 12개 체크포인트를 한 모델씩 실행했습니다. 각 설정은 5개 시나리오, 350건입니다. [전체 측정 결과](reports/2026-12-02-b200.md)

| 대상 | 추측 디코딩 | 설정 수 | 성공 요청 |
|---|---|---:|---:|
| Ergo, DeepSeek-V4.1-Flash-1017, Inkling-2-Small-MXFP8 | DSpark 끔과 켬 | 6 | 2,100 |
| 기존 체크포인트 9개 | 끔 | 9 | 3,150 |
| 합계 | | 15 | 5,250 |

- 12개 모델 모두 곱셈 정답을 냈고, 추론 내용을 반환했으며, 서울을 인자로 날씨 도구를 호출했습니다. A.X-K2는 7,637토큰 입력에서 식별자 검색도 통과했습니다. [A.X-K2 응답](models/ax-k2-fp8/bench-results-current-spec-off/smoke.json)
- **추측 디코딩 검증**은 서버가 제안한 토큰과 모델이 채택한 토큰을 집계했습니다. [모델별 채택률](reports/2026-12-02-b200.md#dspark-토큰-채택률)
- K-EXAONE FP8은 긴 입력 40건을 다시 테스트했습니다. 첫 토큰 지연 p95는 첫 실행에서 7,054.8 ms, 두 번째 실행에서 788.7 ms였습니다. [두 실행의 조건과 원본](reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)

## 모델별 호환성

| 대상 | 문제 | 12월 측정 설정 |
|---|---|---|
| Ring-2.6 | 파서 없이 보낸 도구 요청이 HTTP 400을 반환 | 추론과 XML 도구 호출에 `ling3` 사용 |
| Inkling-NVFP4 | vLLM 0.34.0의 FA4 웜업에서 CUDA 오류 700 발생 | B200 상대 위치 어텐션을 지원하는 0.35 nightly 사용 |
| K-EXAONE NVFP4 | 출력층 이름이 누락돼 BF16 `lm_head`에 양자화를 적용 | `lm_head` 이름을 전달해 체크포인트의 제외 설정 적용 |
| A.X-K2 | 기본 엔진에 A.X-K2 구현이 없고 TorchInductor로 컴파일한 FP8 커널에서 오류 발생 | SKT 희소 어텐션 이식, TorchInductor 끔, 디코딩에 CUDA 그래프 사용 |

오류 메시지와 사용한 패치는 모델별 기록에서 확인할 수 있습니다. [호환성 기록](reports/2026-12-02-compatibility.json)

## 8월 측정

- 4월부터 7월까지 공개된 체크포인트 9개의 성능을 uv 환경에서 측정했습니다. A.X-K2를 제외한 8개는 AWS DLC 기반 Docker에서도 기동과 산술 정답을 확인했습니다. [8월 처리량과 지연](reports/2026-08-b200.md)
- **MTP**는 7개 모델에서 끔과 켬을 비교했습니다. Ring과 A.X-K2는 끈 상태로 측정했습니다.
- K-EXAONE 두 모델은 vLLM 0.26.1 계열 nightly, 나머지 7개는 0.26.0에서 실행했습니다. A.X-K2의 0.26.0 환경에는 SKT 모델 지원을 이식했습니다. [8월 이식 기록](troubleshooting/axk2-vllm-backport.md)

8월에는 Nemotron이 동시 요청 32개 중 16개씩 처리해 나머지 16개가 기다렸습니다. GLM은 같은 부하에서 MTP를 켰을 때 첫 토큰 지연 p95가 456 ms에서 8,250 ms로 늘었습니다.

## 실행과 진단

- **현재 환경**에서 서버 기동, 기능 검증, 성능 측정에는 `runner current`를 사용합니다. [실행 명령](README_ko.md#시작하기), [이미지별 패키지 버전](reports/2026-12-02-environment.json)
- **GPU 메모리**는 가중치 파일 크기를 기준으로 계산합니다. [메모리 계산 방법](guides/hbm-budget-estimation.md)
- **이전 uv 환경**의 CUDA 라이브러리, DeepGEMM 빌드, FlashInfer 버전, 출력층 로드 오류는 증상별로 정리했습니다. [uv 문제 해결](troubleshooting/uv-native-setup-b200.md)
- **측정 이상**은 요청별 지연, 워밍업 여부, 서버 큐, 엔진 인자로 확인합니다. [벤치마크 신뢰성 사례](troubleshooting/benchmark-integrity.md)
