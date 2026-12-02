[English](README.md) | [**한국어**](README_ko.md)

# K-EXAONE-2.0-FP8

총 750B, active 37B 규모의 78-layer MoE 모델입니다. FP8 e4m3 block [128,128]
체크포인트를 사용합니다.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve k-exaone-2.0-fp8`
- **벤치마크** `python3 -m runner current bench k-exaone-2.0-fp8 --spec off`
- **출력 처리량** vLLM `0.34.0`, 단일 요청 84.4 tok/s, 동시 요청 32개에서 1,305.8 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)
- 긴 입력 40건에서 첫 토큰 지연 p95는 7,054.8 ms였습니다. 서버 재기동 후 같은 입력을 다시 측정한 값은 788.7 ms였습니다. [재측정 결과](../../reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify k-exaone-2.0-fp8            # 기동 + 정답 + tool calling
python3 -m runner bench k-exaone-2.0-fp8 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 비활성화(draft 1)입니다. 활성화하려면 `SPEC_DECODING=1`을 지정하세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                    # 켜기
python3 -m runner bench k-exaone-2.0-fp8 --spec on  # 측정
```

### 확인할 사항

- **vLLM nightly와 torch 2.13을 사용합니다.** Stable 0.26.0은
  `ExaoneMoEForCausalLM`으로 등록돼 있어 이 체크포인트의 `ExaoneMoeForCausalLM`을
  해석하지 못합니다. 다른 모델은 vLLM과 torch 버전이 달라 성능 수치를 직접 비교할 수 없습니다.
- **MTP가 작동하지 않습니다.** acceptance rate 0.0%, ITL/TPOT 1.00이고 전 시나리오에서 손해입니다. 이 저장소에서 유일한 사례입니다.
- `--moe-backend deep_gemm`을 명시합니다. `auto`가 선택하는 `flashinfer_trtllm`은
  이 FP8 block-scale MoE 구성에서 오류가 발생했습니다.
- `CUDAGRAPH_MODE`가 `FULL_DECODE_ONLY`입니다. README가 B200에서 생성 붕괴를 경고해서 prefill 그래프를 뺐습니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser qwen3_xml`, `--reasoning-parser qwen3` |
| served-model-name | `k-exaone-2.0-fp8` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
