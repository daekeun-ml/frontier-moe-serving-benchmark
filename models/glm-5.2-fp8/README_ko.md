[English](README.md) | 한국어

# GLM-5.2-FP8

전체 743B, 토큰당 활성 39B인 MoE 모델입니다. 78개 MLA 층에 FP8 E4M3 가중치(128 × 128 블록)와 FP8 KV 캐시를 사용합니다.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8/tree/f33c6dc501ee5a2c7e35155653b1b1abbc320951) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=zai-org/GLM-5.2-FP8 REVISION=f33c6dc501ee5a2c7e35155653b1b1abbc320951 bash scripts/download.sh
python3 -m runner current serve glm-5.2-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `glm-5.2-fp8` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 5토큰), DSpark(초안 7토큰)

DSpark는 별도 초안 모델 `RedHatAI/GLM-5.2-speculator.dspark`를 사용합니다.

```bash
MODEL_ID=RedHatAI/GLM-5.2-speculator.dspark REVISION=cc714308fc4ad68b667a6a71bbf2a344c2ef903b bash scripts/download.sh
```

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify glm-5.2-fp8
python3 -m runner current bench glm-5.2-fp8
python3 -m runner current bench glm-5.2-fp8 --use-mtp
python3 -m runner current bench glm-5.2-fp8 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark) |
|---|---:|
| S1 단일 요청 | 129.1 / 270.4 / 219.5 |
| S2 일반 대화 | 709.2 / 962.8 / 809.3 |
| S3 고부하 | 1,900.5 / 2,311.2 / 1,922.2 |
| S4 문서 요약 | 477.6 / 561.8 / 507.5 |
| S5 코드 생성 | 747.9 / 1,109.7 / 917.6 |

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/) / [DSpark](bench-results-current-dspark/)에서 확인하세요.
