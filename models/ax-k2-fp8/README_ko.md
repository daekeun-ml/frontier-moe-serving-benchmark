[English](README.md) | [**한국어**](README_ko.md)

# A.X-K2-FP8

총 688B, active 33B 규모의 MoE 모델입니다. MLA와 Sparse Gated Attention을 사용하며,
61개 layer로 구성됩니다. Block-scaled FP8 e4m3로 학습됐고 license는 Apache-2.0입니다.

[Hugging Face](https://huggingface.co/skt/A.X-K2) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py) | [vLLM 이식 기록](../../troubleshooting/axk2-vllm-backport.md)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve ax-k2-fp8`
- **벤치마크** `python3 -m runner current bench ax-k2-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 53.6 tok/s, 동시 요청 32개에서 992.2 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)
- SKT 희소 어텐션을 이식했습니다. FP8 커널 오류로 TorchInductor를 끄고 디코딩에 CUDA 그래프를 사용했습니다. 7,637토큰 입력에서 식별자 검색을 통과했습니다. [패치](../../scripts/patch-axk2-support.sh), [장문 응답](bench-results-current-spec-off/smoke.json)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드 + axk2 이식
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify ax-k2-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench ax-k2-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

이 모델은 MTP 경로가 없어 단일 구성으로만 측정했습니다. `--spec on`은 지원하지 않습니다.

### 확인할 사항

- `setup.sh`가 SKT 포크의 지원분을 0.26.0에 이식합니다. `uv sync`를 다시 돌리면 이식분이 사라지므로 preflight가 기동 전에 검사합니다. [이식 상세](../../troubleshooting/axk2-vllm-backport.md)
- `enable_thinking`은 요청별로 적용되지만 `reasoning_content`가 항상 반환되지는 않습니다.
  클라이언트는 이 field가 없는 응답도 처리하도록 구현하세요
  ([client_example.py](client_example.py) 참고).

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser hermes`, `--reasoning-parser deepseek_v3` |
| served-model-name | `ax-k2-fp8` |
| 기동 경로 | uv (0.26.0) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
