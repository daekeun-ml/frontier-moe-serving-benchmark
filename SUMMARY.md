# 전체 요약

9개 체크포인트 전부 기동, 검증, 벤치마크를 마쳤습니다. 성능 수치와 핵심 발견은
[README](README_ko.md)에 있고 `python3 -m runner overview`로 재생성합니다.

이 문서는 모델별 검증 범위, 실행 중 확인한 문제, `runner` 패키지 구조와 추가 검토 항목을
정리합니다.

## 모델별 상태

weights와 KV 캐시 실측값은 [README](README_ko.md)의 비교표에 있습니다.

| 모델 | uv | Docker | 벤치마크 | benchmark.md |
|---|---|---|---|---|
| GLM-5.2-FP8 | ✅ | ✅ | ✅ on/off | ✅ |
| DeepSeek-V4-Pro-FP8 | ✅ | ✅ | ✅ on/off | ✅ |
| MiMo-V2.5-Pro-FP8 | ✅ | ✅ | ✅ on/off | ✅ |
| Ring-2.6-1T-FP8 | ✅ | ✅ | ✅ (MTP 미지원) | ✅ |
| Inkling-NVFP4 | ✅ | ✅ | ✅ on/off | ✅ |
| Nemotron-3-Ultra-BF16 | ✅ | ✅ | ✅ on/off | ✅ |
| K-EXAONE-2.0-FP8 | ✅ | ✅ | ✅ on/off | ✅ |
| K-EXAONE-2.0-NVFP4 | ✅ | ✅ | ✅ on/off | ✅ |
| A.X-K2-FP8 | ✅ | - (이식 필요) | ✅ (MTP 미지원) | ✅ |

K-EXAONE 2개는 vLLM nightly 0.26.1rc1.dev + torch 2.13을 씁니다(stable 0.26.0이 소문자
`ExaoneMoeForCausalLM`을 등록하지 않아서). 나머지 7개와 성능 수치를 직접 비교할 수 없습니다.

A.X-K2는 upstream vLLM에 없는 모델이라 SKT 포크의 지원분을 0.26.0에 이식했습니다
(신규 파일 2개 + 등록 6줄, 기존 코드 수정 없음). vLLM과 torch 버전은 나머지 6개와 같아
비교 가능합니다. Docker 경로는 이미지에 이식을 적용할 수 없어 uv만 지원합니다.
상세: [troubleshooting/axk2-vllm-backport.md](troubleshooting/axk2-vllm-backport.md).

## 확인한 문제와 해결 방법 17가지

상세: [troubleshooting/uv-native-setup-b200.md](troubleshooting/uv-native-setup-b200.md)

1. `libcudart.so`, `libnvrtc.so`, `lib64` 심볼릭 링크 부재
2. `Python.h` 부재 (`python3.12-dev`)
3. nvcc 13.3.73과 CUDA runtime 13.0.96 헤더 불일치 (cccl include 시에만 드러남)
4. DeepGEMM 미포함이라 소스 빌드 필요
5. FlashInfer JIT 컴파일로 기동에 수십 분 소요, `flashinfer-jit-cache`로 해결 (PyPI에 없어 AWS DLC 이미지 빌드 이력에서 인덱스 URL을 찾음)
6. `deep_gemm` import 시 `CUDA_HOME` 필요
7. DeepGEMM 빌드가 시스템 python을 잡아 torch 미발견
8. `uv venv` 재실행 실패, `uv sync`만 호출하도록 변경
9. `nvidia-cutlass-dsl` 4.6.0의 FA4 SM100 버그로 MiMo가 기동하지 않음, 4.7.0으로 override (vllm#51286)
10. Inkling uv 환경에 `scipy` 필요 (vision tower가 요구. DLC에는 있고 nightly에는 없음)
11. Docker에서 DeepGEMM 빌드 시 수학 라이브러리 헤더 48개 부재와 `VLLM_DOCKER_BUILD_CONTEXT=1`
12. `uv sync`가 소스 빌드한 `deep_gemm`을 오류 없이 제거, preflight로 감지

### K-EXAONE 고유 문제 4가지

13. stable 0.26.0이 대문자 `ExaoneMoEForCausalLM`으로 등록, nightly wheel로 우회 (README가 안내하는 git+ 포크 설치는 불필요)
14. `--moe-backend auto`가 고르는 `flashinfer_trtllm`이 블록 스케일 FP8에서 깨짐, `deep_gemm` 지정
15. README의 `num_speculative_tokens: 4`가 체크포인트(`num_nextn_predict_layers: 1`)와 불일치
16. **vLLM 버그.** `exaone_moe.py`가 `ParallelLMHead`에 `prefix`를 넘기지 않아 NVFP4에서 `lm_head`가 양자화됨, `scripts/patch-exaone-lm-head.sh`로 우회 (preflight가 누락을 검사)

### A.X K2 고유 문제 1가지

17. **upstream vLLM에 `AXK2ForCausalLM`이 없음.** `AXK1`은 `indexer=None`으로 고정되어
    Sparse Gated Attention을 표현하지 못하므로 SKT 포크의 지원분을 0.26.0에 이식
    (`scripts/patch-axk2-support.sh`, preflight가 누락 검사). vLLM 버전에 따라 `model_type`
    표기가 달라(`AXK1`, `axk1`) MLA 등록이 누락될 수 있었습니다.

## 벤치마크 신뢰성 문제 10가지

오류 없이 잘못된 숫자가 나온 사례 10건을 방어 장치까지 함께 정리했습니다:
[troubleshooting/benchmark-integrity.md](troubleshooting/benchmark-integrity.md). 10번째 사례
(재측정 시 throughput 미재현)만 원인이 미확정입니다.

## 운용 자동화

CLI 사용법은 [README](README_ko.md#시작하기)에 있습니다. 모듈 구성은 다음과 같습니다.

| 모듈 | 역할 |
|---|---|
| `runner/models.py` | 레지스트리 (정밀도, 가중치 경로, spec 스위치 규약) |
| `runner/server.py` | 기동, READY 대기, `/metrics` 큐 관측 |
| `runner/bench.py` | 시나리오 5개 + 워밍업 + 큐 드레인 + 메타데이터 |
| `runner/results.py` | 요약, 비교, 이상값 판정 |
| `runner/overview.py` | 모델 간 비교표 생성 |
| `runner/smoke.py` | 정답 / 추론 모드 / tool calling |
| `runner/preflight.py` | deep_gemm, FlashInfer 버전, 모델별 패치 점검 |
| `runner/gpu.py` | GPU 점유 확인, 서버 정리 |

`serve.sh`는 플래그 선택 근거가 주석으로 들어 있어 셸로 유지하고 `runner`가 호출합니다.
spec 스위치 규약이 모델마다 갈려서(`SPEC_DECODING` 기본 0, 같은 변수 기본 1,
`NO_SPEC_DECODING`, 스위치 없음) 레지스트리가 이를 관리합니다.

## 추가 검토 항목

- 1M 컨텍스트: 대부분 131072로 측정했습니다.
- DP + EP (`--data-parallel-size 8`): V4-Pro와 Nemotron 레시피가 권장하지만 B200 메모리 여유 확인 필요
- Nemotron NVFP4 (`vram_minimum_gb: 330`): KV 예산이 늘어 `--max-num-seqs`를 올릴 수 있습니다.
- Inkling draft 8: vLLM이 다중 draft를 지원하면 재측정 (현재 1만 허용)
- 측정 조건 확장: `--max-num-seqs` 튜닝(전부 레시피 기본값 고정), prefix caching, request-rate 분산
- Docker 경로 성능: 기동과 정답 검증만 했고 측정은 uv에서만 했습니다.
