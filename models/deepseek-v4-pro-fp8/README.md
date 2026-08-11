# DeepSeek-V4-Pro-FP8

1.6T total / 49B active MoE, CSA + HCA 압축 attention, FP8 e4m3 block [128,128].

[HuggingFace](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 띄우기

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify deepseek-v4-pro-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench deepseek-v4-pro-fp8 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

MTP 기본 꺼짐 (draft 2)입니다. 반대로 하려면 `SPEC_DECODING=1`을 주세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                       # 켜기
python3 -m runner bench deepseek-v4-pro-fp8 --spec on  # 측정
```

## 주의할 점

- 이 저장소에서 유일하게 EP(expert parallel)를 함께 씁니다(`--enable-expert-parallel`).
- MoE 백엔드가 `deep_gemm_mega_moe`입니다. Blackwell에서 레시피가 지정한 값이라 선택이 아닙니다.
- 토큰당 KV는 가장 가볍지만 weights가 커서 총 KV 예산은 작은 편입니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser deepseek_v4`, `--reasoning-parser deepseek_v4`, `--tokenizer-mode deepseek` |
| served-model-name | `deepseek-v4-pro` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
