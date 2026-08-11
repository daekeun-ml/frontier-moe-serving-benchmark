# Inkling-NVFP4

975B total / 41B active MoE, relative attention + short convolution, NVFP4 group 16 (modelopt). 네이티브 멀티모달입니다.

[HuggingFace](https://huggingface.co/thinkingmachines/Inkling-NVFP4) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 띄우기

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify inkling-nvfp4            # 기동 + 정답 + tool calling
python3 -m runner bench inkling-nvfp4 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

MTP 기본 꺼짐 (draft 1)입니다. 반대로 하려면 `SPEC_DECODING=1`을 주세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                 # 켜기
python3 -m runner bench inkling-nvfp4 --spec on  # 측정
```

## 주의할 점

- **BF16 원본은 8×B200에 들어가지 않습니다.** `thinkingmachines/Inkling`이 1773.9 GiB라 NVFP4 체크포인트가 임시 우회가 아니라 공식 경로입니다.
- uv 경로에서는 `scipy`가 없으면 기동하지 않습니다. vision tower가 요구하는데 vLLM 의존성에는 없습니다.
- vLLM 0.26.0은 draft 1개만 허용합니다. 레시피는 Blackwell에 8을 지정하지만 `Inkling MTP currently supports exactly one speculative token`으로 거부됩니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser inkling`, `--reasoning-parser inkling`, `--tokenizer-mode inkling` |
| served-model-name | `inkling-nvfp4` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
