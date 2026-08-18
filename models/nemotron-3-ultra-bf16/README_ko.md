[English](README.md) | [**한국어**](README_ko.md)

# Nemotron-3-Ultra-550B-BF16

총 550B, active 55B 규모의 hybrid Transformer-Mamba MoE 모델입니다. BF16 체크포인트를
사용합니다.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 서버 실행

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify nemotron-3-ultra-bf16            # 기동 + 정답 + tool calling
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

기본값은 MTP 활성화(draft 5)입니다. 비활성화하려면 `SPEC_DECODING=0`을 지정하세요.

```bash
SPEC_DECODING=0 bash uv/serve.sh                          # 끄기
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # 측정
```

## 확인할 사항

- **B200이 공식 검증된 유일한 모델입니다.** 레시피 YAML에 `hardware: b200: verified`가 있습니다.
- `--max-num-seqs 16`입니다(레시피 지정값, 다른 모델은 32). c=32 시나리오의 TTFT가 큰 것은 서버 과부하가 아니라 이 상한의 결과입니다.
- 이 실험에서는 MTP 이득이 가장 크고 손실이 가장 작았습니다. 따라서 기본값을 활성화했습니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3` |
| served-model-name | `nemotron-3-ultra` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
