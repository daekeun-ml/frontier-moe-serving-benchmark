[English](README.md) | 한국어

# K-EXAONE-2.0-NVFP4

전체 750B, 토큰당 활성 37B인 K-EXAONE 2.0의 ModelOpt NVFP4 체크포인트입니다. 양자화 그룹 크기는 16이며 출력층은 BF16입니다.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4/tree/360716a7e9cb1161906061d23fb9c68fe3767d6c) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4 REVISION=360716a7e9cb1161906061d23fb9c68fe3767d6c bash scripts/download.sh
python3 -m runner current serve k-exaone-2.0-nvfp4
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `k-exaone-2.0-nvfp4` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 1토큰)

컨테이너가 `lm_head`를 양자화 대상에서 제외하는 패치를 적용합니다. [출력층 패치](../../scripts/patch-exaone-lm-head.sh)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify k-exaone-2.0-nvfp4
python3 -m runner current bench k-exaone-2.0-nvfp4
python3 -m runner current bench k-exaone-2.0-nvfp4 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 175.6 / 240.6 / - |
| S2 일반 대화 | 966.0 / 793.2 / - |
| S3 고부하 | 2,699.9 / 1,565.2 / - |
| S4 문서 요약 | 704.1 / 683.7 / - |
| S5 코드 생성 | 1,070.6 / 1,142.3 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.
