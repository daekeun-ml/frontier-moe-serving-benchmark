[English](README.md) | 한국어

# Inkling-2-Small-MXFP8

MXFP8 전문가 가중치를 TP8로 서빙합니다. 추론 출력과 도구 호출에는 `inkling` 파서를 사용합니다.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8/tree/14f2cb29a5d0f4c1fda8f645fa339e936c2147a2) | [실행 요건](../../README_ko.md#requirements)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=thinkingmachines/Inkling-2-Small-MXFP8 REVISION=14f2cb29a5d0f4c1fda8f645fa339e936c2147a2 bash scripts/download.sh
python3 -m runner current serve inkling-2-small-mxfp8
```

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef`, TP8
- API 요청의 `model` 값은 `inkling-2-small-mxfp8` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), DSpark(초안 7토큰)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify inkling-2-small-mxfp8
python3 -m runner current bench inkling-2-small-mxfp8
python3 -m runner current bench inkling-2-small-mxfp8 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 271.3 / - / 359.6 |
| S2 일반 대화 | 1,437.1 / - / 1,398.6 |
| S3 고부하 | 3,587.3 / - / 3,254.5 |
| S4 문서 요약 | 1,110.8 / - / 1,122.2 |
| S5 코드 생성 | 1,500.0 / - / 1,691.9 |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)에서 확인하세요.
