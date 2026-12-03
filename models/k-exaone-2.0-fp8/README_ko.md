[English](README.md) | 한국어

# K-EXAONE-2.0-FP8

전체 750B, 토큰당 활성 37B인 78층 MoE 모델입니다. FP8 E4M3 가중치(128 × 128 블록)를 DeepGEMM으로 실행하고 디코딩에 CUDA 그래프를 사용합니다.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8/tree/b219707595c1330a95964abf9a06e38dae2f062c) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8 REVISION=b219707595c1330a95964abf9a06e38dae2f062c bash scripts/download.sh
python3 -m runner current serve k-exaone-2.0-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `k-exaone-2.0-fp8` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 1토큰)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify k-exaone-2.0-fp8
python3 -m runner current bench k-exaone-2.0-fp8
python3 -m runner current bench k-exaone-2.0-fp8 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 84.4 / 77.6 / - |
| S2 일반 대화 | 469.1 / 407.1 / - |
| S3 고부하 | 1,305.8 / 1,172.1 / - |
| S4 문서 요약 | 243.0 / 295.4 / - |
| S5 코드 생성 | 501.6 / 392.3 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.

긴 입력 40건의 첫 토큰 지연 p95는 첫 실행에서 7,054.8 ms, 서버 재시작 후 788.7 ms였습니다. [두 실행 비교](../../reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)
