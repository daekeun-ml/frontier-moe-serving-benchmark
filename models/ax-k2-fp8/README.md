# A.X-K2-FP8

688B total / 33B active MoE, MLA + Sparse Gated Attention, 61 layer, block-scaled FP8 e4m3. native FP8 학습이고 Apache-2.0입니다.

[HuggingFace](https://huggingface.co/skt/A.X-K2) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py) | [vLLM 이식 기록](../../troubleshooting/axk2-vllm-backport.md)

## 띄우기

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드 + axk2 이식
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify ax-k2-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench ax-k2-fp8 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

이 모델은 MTP 경로가 없어 단일 구성으로만 측정했습니다. `--spec on`을 쓸 수 없습니다.

## 주의할 점

- **upstream vLLM에 이 모델이 없습니다.** `setup.sh`가 SKT 포크의 지원분을 0.26.0에 이식합니다. `uv sync`를 다시 돌리면 이식분이 사라지므로 preflight가 기동 전에 검사합니다 ([이식 상세](../../troubleshooting/axk2-vllm-backport.md)).
- Docker 경로가 없습니다. 이미지에 이식을 적용할 수 없습니다.
- `enable_thinking`은 요청 단위로 듣지만 `reasoning_content`가 항상 채워지지는 않습니다. 클라이언트는 없을 때도 동작하도록 짜세요([client_example.py](client_example.py) 참고).

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser hermes`, `--reasoning-parser deepseek_v3` |
| served-model-name | `ax-k2-fp8` |
| 기동 경로 | uv 전용 |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
