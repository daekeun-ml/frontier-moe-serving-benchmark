[English](README.md) | 한국어

# Ring-2.6-1T-FP8

전체 1T, 토큰당 활성 50B인 추론 모델입니다. 선형 어텐션과 MLA를 결합하며, 토큰별 동적 FP8 양자화를 사용합니다.

[Hugging Face](https://huggingface.co/inclusionAI/Ring-2.6-1T/tree/2314abdf9e380b7fa7b4b79369ceb5f69cc46b32) | [실행 요건](../../README_ko.md#requirements) | [클라이언트 예제](client_example.py)

## Docker 실행

저장소 루트에서 실행하세요. 다운로드 스크립트는 호스트의 `hf` 또는 `uvx`를 사용합니다.

```bash
MODEL_ID=inclusionAI/Ring-2.6-1T REVISION=2314abdf9e380b7fa7b4b79369ceb5f69cc46b32 bash scripts/download.sh
python3 -m runner current serve ring-2.6-1t-fp8
```

- vLLM `0.34.0`, TP8
- API 요청의 `model` 값은 `ring-2.6-1t` (`http://127.0.0.1:8000/v1`)
- 추측 디코딩 옵션은 off(기본값), MTP(초안 1토큰)

`ling3` 파서가 추론 출력과 XML 도구 호출을 처리합니다. MTP를 켜면 선형 어텐션에 채택 토큰 수를 전달하는 패치를 적용합니다. [vLLM 수정안](https://github.com/vllm-project/vllm/pull/70956) | [검증 결과](bench-results-current-mtp/smoke.json)

## 검증과 벤치마크

`serve`가 실행 중이면 `Ctrl+C`로 종료하세요. `verify`와 `bench`는 각각 서버를 시작합니다.

```bash
python3 -m runner current verify ring-2.6-1t-fp8
python3 -m runner current bench ring-2.6-1t-fp8
python3 -m runner current bench ring-2.6-1t-fp8 --use-mtp
```

## 시나리오별 출력 처리량

서버 전체가 초당 생성한 출력 토큰 수입니다. [12개 모델 비교](../../README_ko.md#모델-비교-결과)

| 시나리오 | 출력 tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 단일 요청 | 83.7 / 72.3 / - |
| S2 일반 대화 | 414.0 / 279.0 / - |
| S3 고부하 | 790.8 / 690.0 / - |
| S4 문서 요약 | 272.0 / 207.2 / - |
| S5 코드 생성 | 464.9 / 278.3 / - |

[^unsupported]: `-`는 이 모델의 현재 vLLM 설정에서 미지원.

측정 원본은 [off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)에서 확인하세요.
