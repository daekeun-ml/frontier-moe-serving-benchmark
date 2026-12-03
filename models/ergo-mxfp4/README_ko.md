[English](README.md) | 한국어

# Amazon Ergo

Amazon FMR 전용 vLLM 빌드에서 MXFP4 전문가 가중치를 텐서 병렬 8(TP8), 전문가 병렬 8(EP8)로 서빙합니다. 전역 어텐션에는 FP8 KV 캐시를 사용합니다.

[Hugging Face](https://huggingface.co/Amazon-FMR/Ergo/tree/368c86648a928e769539f3f720a42aa85450d1eb) | [실행 요건](../../README_ko.md#requirements)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=Amazon-FMR/Ergo REVISION=368c86648a928e769539f3f720a42aa85450d1eb bash scripts/download.sh
python3 -m runner current serve ergo-mxfp4
```

- vLLM `0.1.dev26190+g7fd7b0f93.d20261201`, TP8
- API 요청의 `model` 값은 `ergo-mxfp4` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), DSpark(초안 8토큰)

DSpark는 별도 초안 모델 `Amazon-FMR/Ergo-dspark`를 사용합니다.

```bash
MODEL_ID=Amazon-FMR/Ergo-dspark REVISION=dd6ea892381880c614a3b6167efb37ebd6dc781f bash scripts/download.sh
```

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify ergo-mxfp4
python3 -m runner current bench ergo-mxfp4
python3 -m runner current bench ergo-mxfp4 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 98.0 / - / 201.4 |
| S2 일반 대화 | 647.4 / - / 1,023.7 |
| S3 고부하 | 1,858.7 / - / 2,482.3 |
| S4 문서 요약 | 523.8 / - / 741.7 |
| S5 코드 생성 | 665.7 / - / 1,280.0 |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)에서 확인하세요.
