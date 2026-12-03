[English](README.md) | 한국어

# A.X-K2-FP8

전체 688B, 토큰당 활성 33B인 MoE 모델입니다. MLA와 희소 게이트 어텐션을 결합한 61개 층을 블록 스케일 FP8로 학습했습니다. 라이선스는 Apache-2.0입니다.

[Hugging Face](https://huggingface.co/skt/A.X-K2/tree/52db6630c21d47cee9abdf126d121d4d3abefb33) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=skt/A.X-K2 REVISION=52db6630c21d47cee9abdf126d121d4d3abefb33 bash scripts/download.sh
python3 -m runner current serve ax-k2-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `ax-k2-fp8` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), DSpark(초안 5토큰)

컨테이너가 SKT 희소 어텐션 패치를 적용합니다. TorchInductor를 끄고 디코딩에는 CUDA 그래프를 사용합니다. DSpark 실행에는 별도 초안 `skt/A.X-K2-DSpark`와 동기 스케줄링을 사용합니다. [패치](../../scripts/patch-axk2-support.sh) | [7,637토큰 입력 검증](bench-results-current-spec-off/smoke.json)

```bash
MODEL_ID=skt/A.X-K2-DSpark REVISION=0b278334dfce313dd54dca45b79c5df40f7bf212 bash scripts/download.sh
```

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify ax-k2-fp8
python3 -m runner current bench ax-k2-fp8
python3 -m runner current bench ax-k2-fp8 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 53.6 / - / 87.6 |
| S2 일반 대화 | 295.8 / - / 316.9 |
| S3 고부하 | 992.2 / - / 576.0 |
| S4 문서 요약 | 164.2 / - / 270.9 |
| S5 코드 생성 | 331.9 / - / 380.2 |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [DSpark](bench-results-current-dspark/)에서 확인하세요.
