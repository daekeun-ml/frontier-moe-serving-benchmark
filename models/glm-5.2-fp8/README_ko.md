[English](README.md) | [**한국어**](README_ko.md)

# GLM-5.2-FP8

총 743B, active 39B 규모의 MoE 모델입니다. 78개 MLA layer와 FP8 e4m3 block
[128,128] 체크포인트로 구성됩니다.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 서버 실행

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify glm-5.2-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench glm-5.2-fp8 --spec off  # 5개 시나리오 측정
```

## 추측 디코딩 (MTP)

기본값은 MTP 활성화입니다. 비활성화하려면 `NO_SPEC_DECODING=1`을 지정하세요.

```bash
NO_SPEC_DECODING=1 bash uv/serve.sh             # 끄기
python3 -m runner bench glm-5.2-fp8 --spec off  # 측정
```

## 확인할 사항

- MTP를 켜면 단일 요청은 크게 빨라지지만 concurrency 32에서는 throughput이 낮아집니다.
  실제 workload에서 두 구성을 비교하세요.
- MTP on에서 TPOT와 ITL이 크게 갈라집니다. 체감 속도는 TPOT로 읽어야 합니다.

## 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser glm47`, `--reasoning-parser glm45` |
| served-model-name | `glm-5.2-fp8` |
| 기동 경로 | uv, Docker (AWS DLC) |

`uv/serve.sh`에 플래그마다 왜 그 값인지 주석으로 적어두었습니다. 기본값은 환경변수로
덮어쓸 수 있습니다(`MODEL_DIR`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `TP`, `PORT` 등).

측정 조건을 통일하려고 카드나 레시피의 권장값을 바꾼 곳이 있고, 무엇을 바꿨는지도
`serve.sh` 주석에 있습니다.
