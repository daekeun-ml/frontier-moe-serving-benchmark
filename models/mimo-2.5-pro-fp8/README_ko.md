[English](README.md) | [**한국어**](README_ko.md)

# MiMo-V2.5-Pro-FP8

총 1.02T, active 42B 규모의 MoE 모델입니다. Full attention과 SWA 128을 6:1로
구성한 hybrid attention과 FP8 e4m3 block [128,128] 체크포인트를 사용합니다.

[Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) | [측정 결과와 분석](benchmark.md) | [클라이언트 예제](client_example.py)

## 서버 실행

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

기본값은 MTP 비활성화(draft 1)입니다. 활성화하려면 `SPEC_DECODING=1`을 지정하세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # 켜기
python3 -m runner bench mimo-2.5-pro-fp8 --spec on  # 측정
```

## 확인할 사항

- `MAX_MODEL_LEN` 기본값이 `auto`(1M)입니다. hybrid attention 덕분에 1M에서도 KV 예산이 넉넉합니다.
- `GPU_UTIL` 기본값이 0.95로 다른 모델(0.9)보다 높습니다.
- `nvidia-cutlass-dsl` 4.6.0에서는 서버 기동이 실패합니다. `pyproject.toml`에서
  4.7.0으로 override해야 합니다
  ([근거](../../troubleshooting/uv-native-setup-b200.md#9-nvidia-cutlass-dsl-버전을-올려야-합니다-460-회귀)).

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
