[English](README.md) | [**한국어**](README_ko.md)

# Nemotron-3-Ultra-550B-BF16

총 550B, active 55B 규모의 hybrid Transformer-Mamba MoE 모델입니다. BF16 체크포인트를
사용합니다.

[Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve nemotron-3-ultra-bf16`
- **벤치마크** `python3 -m runner current bench nemotron-3-ultra-bf16 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 173.0 tok/s, 동시 요청 32개에서 2,081.0 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify nemotron-3-ultra-bf16            # 기동 + 정답 + tool calling
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 활성화(draft 5)입니다. 비활성화하려면 `SPEC_DECODING=0`을 지정하세요.

```bash
SPEC_DECODING=0 bash uv/serve.sh                          # 끄기
python3 -m runner bench nemotron-3-ultra-bf16 --spec off  # 측정
```

### 확인할 사항

- **B200이 공식 검증된 유일한 모델입니다.** 레시피 YAML에 `hardware: b200: verified`가 있습니다.
- 8월에는 `--max-num-seqs 16`으로 설정해 동시에 들어온 요청 32개 중 16개가 기다렸습니다.
- 이 실험에서는 MTP 이득이 가장 크고 손실이 가장 작았습니다. 따라서 기본값을 활성화했습니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3` |
| served-model-name | `nemotron-3-ultra` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
