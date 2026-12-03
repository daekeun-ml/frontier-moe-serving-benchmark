[English](README.md) | 한국어

# Inkling-NVFP4

전체 975B, 토큰당 활성 41B인 멀티모달 MoE 모델입니다. 상대 위치 어텐션과 짧은 합성곱을 사용하며, 가중치는 ModelOpt NVFP4(그룹 크기 16) 형식입니다.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-NVFP4/tree/42a75a99a40eb2ba1e0717db6357a0bf15205044) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=thinkingmachines/Inkling-NVFP4 REVISION=42a75a99a40eb2ba1e0717db6357a0bf15205044 bash scripts/download.sh
python3 -m runner current serve inkling-nvfp4
```

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef`, TP8
- API 요청의 `model` 값은 `inkling-nvfp4` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 1토큰)

vLLM 0.34.0의 FA4 워밍업에서 CUDA 오류 700이 발생해 0.35 nightly를 사용합니다. MTP를 켜면 체크포인트의 BF16 초안 층 8개 중 1개를 로드합니다. [MTP 패치](../../scripts/patch-inkling-mtp.sh)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify inkling-nvfp4
python3 -m runner current bench inkling-nvfp4
python3 -m runner current bench inkling-nvfp4 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 171.3 / 233.6 / - |
| S2 일반 대화 | 1,001.3 / 1,284.1 / - |
| S3 고부하 | 2,869.4 / 3,475.3 / - |
| S4 문서 요약 | 702.7 / 800.8 / - |
| S5 코드 생성 | 998.2 / 1,370.2 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.
