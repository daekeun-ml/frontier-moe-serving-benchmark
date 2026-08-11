# MiMo-V2.5-Pro-FP8

1.02T total / 42B active MoE, hybrid attention(full + SWA 128을 6:1), FP8 e4m3 block [128,128].

[HuggingFace](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 띄우기

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify mimo-2.5-pro-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench mimo-2.5-pro-fp8 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

MTP 기본 꺼짐 (draft 1)입니다. 반대로 하려면 `SPEC_DECODING=1`을 주세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # 켜기
python3 -m runner bench mimo-2.5-pro-fp8 --spec on  # 측정
```

## 주의할 점

- `MAX_MODEL_LEN` 기본값이 `auto`(1M)입니다. hybrid attention 덕분에 1M에서도 KV 예산이 넉넉합니다.
- `GPU_UTIL` 기본값이 0.95로 다른 모델(0.9)보다 높습니다.
- `nvidia-cutlass-dsl` 4.6.0에서는 기동조차 되지 않습니다. pyproject의 4.7.0 override가 필수입니다 ([근거](../../troubleshooting/uv-native-setup-b200.md#9-nvidia-cutlass-dsl-버전을-올려야-합니다-460-회귀)).

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser mimo`, `--reasoning-parser mimo` |
| served-model-name | `mimo-v2.5-pro` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
