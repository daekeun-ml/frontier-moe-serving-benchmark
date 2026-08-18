[English](README.md) | [**한국어**](README_ko.md)

# Ring-2.6-1T-FP8

총 1T, active 50B 규모의 thinking 전용 MoE 모델입니다. Hybrid linear attention과
MLA를 사용하며, FP8 dynamic per-token(compressed-tensors) 체크포인트로 배포합니다.

[Hugging Face](https://huggingface.co/inclusionAI/Ring-2.6-1T) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 서버 실행

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify ring-2.6-1t-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench ring-2.6-1t-fp8 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

이 모델은 MTP 경로가 없어 단일 구성으로만 측정했습니다. `--spec on`은 지원하지 않습니다.

## 확인할 사항

- **전용 parser가 없습니다.** `<think>` 태그가 `content`에 포함되며 tool calling도
  지원하지 않습니다. 클라이언트에서 reasoning 영역을 직접 분리해야 합니다.
- throughput은 이 저장소에서 가장 낮지만 TTFT 변동은 가장 작습니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | 없음 (`REASONING_PARSER` 환경변수로 실험 가능) |
| served-model-name | `ring-2.6-1t` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
