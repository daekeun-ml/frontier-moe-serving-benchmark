[English](README.md) | [**한국어**](README_ko.md)

# DeepSeek-V4-Pro-FP8

총 1.6T, active 49B 규모의 MoE 모델입니다. CSA와 HCA로 attention을 압축하며,
FP8 e4m3 block [128,128] 체크포인트를 사용합니다.

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve deepseek-v4-pro-fp8`
- **벤치마크** `python3 -m runner current bench deepseek-v4-pro-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 91.2 tok/s, 동시 요청 32개에서 1,941.5 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify deepseek-v4-pro-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench deepseek-v4-pro-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 비활성화(draft 2)입니다. 활성화하려면 `SPEC_DECODING=1`을 지정하세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                       # 켜기
python3 -m runner bench deepseek-v4-pro-fp8 --spec on  # 측정
```

### 확인할 사항

- 이 저장소에서 유일하게 EP(expert parallel)를 함께 씁니다(`--enable-expert-parallel`).
- MoE backend는 vLLM Blackwell recipe가 지정한 `deep_gemm_mega_moe`를 사용합니다.
- 토큰당 KV는 가장 가볍지만 weights가 커서 총 KV 예산은 작은 편입니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser deepseek_v4`, `--reasoning-parser deepseek_v4`, `--tokenizer-mode deepseek` |
| served-model-name | `deepseek-v4-pro` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
