[English](README.md) | 한국어

# DeepSeek-V4-Pro-FP8

전체 1.6T, 토큰당 활성 49B인 MoE 모델입니다. CSA와 HCA로 KV 캐시를 압축하고, TP8과 전문가 병렬을 함께 사용합니다.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4-Pro REVISION=b5968e9190ef611bbf34a7229255be88a0e937c1 bash scripts/download.sh
python3 -m runner current serve deepseek-v4-pro-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `deepseek-v4-pro` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 2토큰), DSpark(초안 7토큰)

DSpark는 본체와 초안이 함께 들어 있는 `deepseek-ai/DeepSeek-V4-Pro-DSpark` 체크포인트를 사용합니다.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4-Pro-DSpark REVISION=7c09739fd136abfb70a49ec334157f65f45b52cd bash scripts/download.sh
```

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify deepseek-v4-pro-fp8
python3 -m runner current bench deepseek-v4-pro-fp8
python3 -m runner current bench deepseek-v4-pro-fp8 --use-mtp
python3 -m runner current bench deepseek-v4-pro-fp8 --use-dspark
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark) |
|---|---:|
| S1 단일 요청 | 91.2 / 156.9 / 167.4 |
| S2 일반 대화 | 630.9 / 920.4 / 696.0 |
| S3 고부하 | 1,941.5 / 2,581.6 / 1,238.6 |
| S4 문서 요약 | 454.6 / 480.7 / 511.3 |
| S5 코드 생성 | 638.3 / 991.7 / 982.4 |

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/) / [DSpark](bench-results-current-dspark/)에서 확인하세요.
