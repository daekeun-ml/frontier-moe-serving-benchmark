# B200 Docker 문제 해결

`runner current`로 모델을 실행할 때 발생하는 오류와 저장된 벤치마크 결과를 확인하는 방법입니다. [실행 요건과 명령](../README_ko.md#시작하기)

## 서버 시작 오류

저장소 루트에서 아래 명령을 실행하면 체크포인트 파일, Docker 데몬, 호스트의 GPU 수를 확인할 수 있습니다. `glm-5.2-fp8`을 실행할 모델 키로 바꾸세요.

```bash
python3 -m runner preflight glm-5.2-fp8 --mode current
```

| 증상 | 확인 방법 |
|---|---|
| `Missing checkpoint index` 또는 `checkpoint shards missing` | `MODELS_ROOT`가 다운로드 경로와 같은지 확인합니다. 가중치 파일이 빠졌다면 모델 가이드의 다운로드 명령을 다시 실행합니다. |
| `TP8 needs eight GPUs` 또는 Docker 연결 오류 | `nvidia-smi -L`로 GPU 8장이 보이는지, `docker version`으로 데몬이 응답하는지 확인합니다. 컨테이너에서 GPU를 쓰려면 NVIDIA Container Toolkit이 필요합니다. |
| `A model is already serving on port` | `verify`와 `bench`도 서버를 시작합니다. 실행 중인 `serve`를 `Ctrl+C`로 종료하거나 `--port`로 빈 포트를 지정합니다. |
| DSpark 체크포인트 누락 | Ergo, GLM-5.2, A.X-K2는 모델과 별도 초안을 `MODELS_ROOT` 아래에 각각 받습니다. DeepSeek-V4-Pro는 DSpark 초안을 포함한 전용 체크포인트를 받습니다. [체크포인트 목록](../README_ko.md#벤치마크) |
| 컨테이너 종료 또는 시작 시간 초과 | CLI에 표시된 `.logs/`의 서버 로그에서 첫 오류를 확인합니다. 기능 검증 결과는 `smoke.json`, 벤치마크 실행 중 발생한 예외는 `failure.json`에 기록됩니다. |

## 모델별 오류

`runner current`가 모델에 맞는 이미지와 패치를 선택합니다.

| 모델과 증상 | 현재 Docker 설정 |
|---|---|
| Ring-2.6에서 도구 호출 시 HTTP 400 | `ling3` 파서로 XML 도구 호출을 처리합니다. MTP를 켜면 선형 어텐션에 채택 토큰 수를 전달합니다. [Ring 실행 가이드](../models/ring-2.6-1t-fp8/README_ko.md) |
| Inkling-NVFP4에서 FA4 워밍업 중 CUDA 오류 700 | 0.35 nightly를 사용합니다. MTP 초안 가중치는 BF16으로 로드합니다. [Inkling 실행 가이드](../models/inkling-nvfp4/README_ko.md) |
| K-EXAONE NVFP4에서 출력층 가중치 크기 불일치 | `lm_head`를 양자화에서 제외해 BF16 출력층을 로드합니다. [K-EXAONE 실행 가이드](../models/k-exaone-2.0-nvfp4/README_ko.md) |
| A.X-K2에서 모델 로딩 또는 FP8 커널 컴파일 실패 | SKT 희소 어텐션 패치를 적용하고 TorchInductor를 끈 상태에서 디코딩 CUDA 그래프를 사용합니다. 긴 입력의 식별자 검색 결과는 `smoke.json`의 `sparse_retrieval`에서 확인합니다. [A.X-K2 실행 가이드](../models/ax-k2-fp8/README_ko.md) |

## 벤치마크 결과 점검

전체 모델을 비교하거나 한 설정의 결과를 다시 볼 때는 저장된 JSON을 읽습니다.

```bash
python3 -m runner overview --current
python3 -m runner summary models/glm-5.2-fp8/bench-results-current-mtp
```

- 실행 조건은 시나리오 JSON의 `runner_meta`에서 확인합니다. 이미지, 체크포인트 리비전, 엔진 인자, 추측 디코딩 방식이 기록됩니다. 이전 결과에 `decoding_method`가 없으면 `engine_args`의 `--speculative-config`와 `spec` 값을 확인하세요.
- 첫 토큰 지연이 크면 `ttfts`에서 느린 요청을 찾고, 해당 시나리오의 워밍업 로그와 서버 큐 경고를 확인합니다. 스트리밍 출력 간격은 `itls`에 있습니다. [같은 조건에서 S4를 두 번 측정한 사례](../reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)
- MTP와 DSpark의 초안 채택률은 `spec-counters.json`의 채택 토큰 수를 제안 토큰 수로 나눠 계산합니다. 두 값 모두 기능 검증과 워밍업을 포함한 서버 실행 전체의 누적값입니다.
- 추가 측정을 별도로 보관하려면 `bench`에 `--out <새 폴더>`를 지정합니다. 같은 폴더를 사용하면 이전 시나리오의 JSON과 로그를 교체합니다.
