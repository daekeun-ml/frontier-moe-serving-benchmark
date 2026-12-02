[English](README.md) | [**한국어**](README_ko.md)

# MiMo-V2.5-Pro-FP8

총 1.02T, active 42B 규모의 MoE 모델입니다. Full attention과 SWA 128을 6:1로
구성한 hybrid attention과 FP8 e4m3 block [128,128] 체크포인트를 사용합니다.

[Hugging Face](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve mimo-2.5-pro-fp8`
- **벤치마크** `python3 -m runner current bench mimo-2.5-pro-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 151.2 tok/s, 동시 요청 32개에서 1,980.1 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify mimo-2.5-pro-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench mimo-2.5-pro-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 비활성화(draft 1)입니다. 활성화하려면 `SPEC_DECODING=1`을 지정하세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # 켜기
python3 -m runner bench mimo-2.5-pro-fp8 --spec on  # 측정
```

### 확인할 사항

- `MAX_MODEL_LEN` 기본값이 `auto`(1M)입니다. hybrid attention 덕분에 1M에서도 KV 예산이 넉넉합니다.
- `GPU_UTIL` 기본값이 0.95로 다른 모델(0.9)보다 높습니다.
- `nvidia-cutlass-dsl` 4.6.0에서는 서버 기동이 실패합니다. `pyproject.toml`에서
  4.7.0으로 override해야 합니다
  ([근거](../../troubleshooting/uv-native-setup-b200.md#9-nvidia-cutlass-dsl-버전을-올려야-합니다-460-회귀)).

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser mimo`, `--reasoning-parser mimo` |
| served-model-name | `mimo-v2.5-pro` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
