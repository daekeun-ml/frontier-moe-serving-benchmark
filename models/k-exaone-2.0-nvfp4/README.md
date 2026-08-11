# K-EXAONE-2.0-NVFP4

같은 K-EXAONE 2.0의 NVFP4 group 16 (modelopt) 변형. 750B total / 37B active.

[HuggingFace](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 띄우기

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify k-exaone-2.0-nvfp4            # 기동 + 정답 + tool calling
python3 -m runner bench k-exaone-2.0-nvfp4 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

MTP 기본 꺼짐 (draft 1)입니다. 반대로 하려면 `SPEC_DECODING=1`을 주세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                      # 켜기
python3 -m runner bench k-exaone-2.0-nvfp4 --spec on  # 측정
```

## 주의할 점

- **`lm_head` 패치 없이는 기동하지 않습니다.** vLLM `exaone_moe.py`가 `ParallelLMHead`에 `prefix`를 넘기지 않아 `lm_head`가 양자화되고 shape이 절반이 됩니다(3072 대 6144). `setup.sh`가 패치를 적용하고 preflight가 누락을 검사합니다 ([근거](../../troubleshooting/uv-native-setup-b200.md#12-k-exaone-nvfp4가-lm_head-shape-불일치로-로드에-실패합니다)).
- **vLLM nightly + torch 2.13을 씁니다.** FP8 변형과 같은 이유입니다.
- MTP는 채택은 되지만(acceptance 38.9~51.8%) throughput 이득은 거의 없습니다. FP8 변형과 다른 점입니다.
- KV 캐시가 이 저장소에서 가장 큽니다. 4-bit 양자화의 품질 손실은 측정하지 않았습니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser qwen3_xml`, `--reasoning-parser qwen3` |
| served-model-name | `k-exaone-2.0-nvfp4` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
