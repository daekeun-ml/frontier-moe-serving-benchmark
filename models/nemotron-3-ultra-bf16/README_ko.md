[English](README.md) | 한국어

# Nemotron-3-Ultra-550B-BF16

전체 550B, 토큰당 활성 55B인 BF16 MoE 모델입니다. Transformer와 Mamba 층을 함께 쓰며, KV 캐시는 FP8, Mamba 상태 캐시는 FP32로 설정합니다.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 REVISION=77df655d5e9f8362164ed14dd8b48f8bce657498 bash scripts/download.sh
python3 -m runner current serve nemotron-3-ultra-bf16
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `nemotron-3-ultra` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 5토큰)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify nemotron-3-ultra-bf16
python3 -m runner current bench nemotron-3-ultra-bf16
python3 -m runner current bench nemotron-3-ultra-bf16 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 173.0 / 346.4 / - |
| S2 일반 대화 | 848.6 / 1,252.4 / - |
| S3 고부하 | 2,081.0 / 3,003.0 / - |
| S4 문서 요약 | 548.8 / 719.8 / - |
| S5 코드 생성 | 976.6 / 2,499.3 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.
