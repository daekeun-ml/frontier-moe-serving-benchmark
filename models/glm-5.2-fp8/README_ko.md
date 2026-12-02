[English](README.md) | [**한국어**](README_ko.md)

# GLM-5.2-FP8

총 743B, active 39B 규모의 MoE 모델입니다. 78개 MLA layer와 FP8 e4m3 block
[128,128] 체크포인트로 구성됩니다.

[Hugging Face](https://huggingface.co/zai-org/GLM-5.2-FP8) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve glm-5.2-fp8`
- **벤치마크** `python3 -m runner current bench glm-5.2-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 129.1 tok/s, 동시 요청 32개에서 1,900.5 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify glm-5.2-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench glm-5.2-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 활성화입니다. 비활성화하려면 `NO_SPEC_DECODING=1`을 지정하세요.

```bash
NO_SPEC_DECODING=1 bash uv/serve.sh             # 끄기
python3 -m runner bench glm-5.2-fp8 --spec off  # 측정
```

### 확인할 사항

- MTP를 켜면 단일 요청은 크게 빨라지지만 concurrency 32에서는 throughput이 낮아집니다.
  실제 workload에서 두 구성을 비교하세요.
- MTP on에서 TPOT와 ITL이 크게 갈라집니다. 체감 속도는 TPOT로 읽어야 합니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser glm47`, `--reasoning-parser glm45` |
| served-model-name | `glm-5.2-fp8` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
