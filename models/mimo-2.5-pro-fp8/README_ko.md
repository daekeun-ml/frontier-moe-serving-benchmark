[English](README.md) | 한국어

# MiMo-V2.5-Pro-FP8

전체 1.02T, 토큰당 활성 42B인 MoE 모델입니다. 전체 어텐션과 128토큰 슬라이딩 윈도 어텐션을 조합하며 FP8 E4M3 가중치(128 × 128 블록)를 사용합니다.

[Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/tree/c3b82a1356f9b15a1b903d7840f5277ce5944e70) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=XiaomiMiMo/MiMo-V2.5-Pro REVISION=c3b82a1356f9b15a1b903d7840f5277ce5944e70 bash scripts/download.sh
python3 -m runner current serve mimo-2.5-pro-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `mimo-v2.5-pro` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 1토큰)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify mimo-2.5-pro-fp8
python3 -m runner current bench mimo-2.5-pro-fp8
python3 -m runner current bench mimo-2.5-pro-fp8 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 151.2 / 200.2 / - |
| S2 일반 대화 | 764.5 / 952.4 / - |
| S3 고부하 | 1,980.1 / 2,236.7 / - |
| S4 문서 요약 | 494.1 / 578.8 / - |
| S5 코드 생성 | 796.3 / 1,054.5 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.
