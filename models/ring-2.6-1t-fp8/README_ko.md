[English](README.md) | [**한국어**](README_ko.md)

# Ring-2.6-1T-FP8

총 1T, active 50B 규모의 thinking 전용 MoE 모델입니다. Hybrid linear attention과
MLA를 사용하며, FP8 dynamic per-token(compressed-tensors) 체크포인트로 배포합니다.

[Hugging Face](https://huggingface.co/inclusionAI/Ring-2.6-1T) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve ring-2.6-1t-fp8`
- **벤치마크** `python3 -m runner current bench ring-2.6-1t-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 83.7 tok/s, 동시 요청 32개에서 790.8 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)
- 추론과 XML 도구 호출에 `ling3` 파서를 사용했습니다. 서울을 인자로 한 `get_weather` 호출을 확인했습니다.

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify ring-2.6-1t-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench ring-2.6-1t-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

이 모델은 MTP 경로가 없어 단일 구성으로만 측정했습니다. `--spec on`은 지원하지 않습니다.

### 확인할 사항

- **전용 parser가 없습니다.** `<think>` 태그가 `content`에 포함되며 tool calling도
  지원하지 않습니다. 클라이언트에서 reasoning 영역을 직접 분리해야 합니다.
- throughput은 이 저장소에서 가장 낮지만 TTFT 변동은 가장 작습니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | 없음 (`REASONING_PARSER` 환경변수로 실험 가능) |
| served-model-name | `ring-2.6-1t` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
