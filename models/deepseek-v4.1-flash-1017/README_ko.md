[English](README.md) | 한국어

# DeepSeek-V4.1-Flash-1017

MXFP4 전문가와 MXFP8 밀집층을 텍스트 모드로 실행합니다. Engram 테이블은 CPU 메모리에 둡니다.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | [실행 요건](../../README_ko.md#requirements)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `deepseek-v4.1-flash-1017` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), DSpark(초안 5토큰)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify deepseek-v4.1-flash-1017
python3 -m runner current bench deepseek-v4.1-flash-1017
python3 -m runner current bench deepseek-v4.1-flash-1017 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 254.5 / - / 404.8 |
| S2 일반 대화 | 1,461.0 / - / 1,936.0 |
| S3 고부하 | 3,818.3 / - / 4,158.1 |
| S4 문서 요약 | 1,100.1 / - / 1,372.8 |
| S5 코드 생성 | 1,485.7 / - / 2,294.0 |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-spec-off/) / [DSpark](bench-results-spec-on/)에서 확인하세요.

동시 요청 32개에서 DSpark를 켜면 처리량은 늘고 첫 토큰 지연 p95도 189.4 ms에서 1,345.3 ms로 늘었습니다.
