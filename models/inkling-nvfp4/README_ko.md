[English](README.md) | [**한국어**](README_ko.md)

# Inkling-NVFP4

총 975B, active 41B 규모의 multimodal MoE 모델입니다. Relative attention과 short
convolution을 사용하며, NVFP4 group 16(ModelOpt) 체크포인트로 배포합니다.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-NVFP4) | [8월 측정 결과](benchmark.md) | [클라이언트 예제](client_example.py)

## 12월 B200 실행

저장소 루트에서 실행합니다.

- **서빙** `python3 -m runner current serve inkling-nvfp4`
- **벤치마크** `python3 -m runner current bench inkling-nvfp4 --spec off`
- **출력 처리량** vLLM `0.35.0rc1.dev16+g1b7ddf0ef`, 단일 요청 171.3 tok/s, 동시 요청 32개에서 2,869.4 tok/s. [12월 결과 JSON](bench-results-current-spec-off/)
- 정식 0.34.0에서 FA4 상대 위치 어텐션 웜업 중 CUDA 오류 700이 발생해 0.35 nightly를 사용했습니다.

## 8월 환경과 실행 방법

```bash
cd uv && bash setup.sh  # 최초 1회. venv 생성 + DeepGEMM 빌드
bash serve.sh           # 포트 8000
```

저장소 루트에서 `runner`로 검증과 측정을 돌립니다.

```bash
python3 -m runner verify inkling-nvfp4            # 기동 + 정답 + tool calling
python3 -m runner bench inkling-nvfp4 --spec off  # 5개 시나리오 측정
```

### 추측 디코딩 (MTP)

기본값은 MTP 비활성화(draft 1)입니다. 활성화하려면 `SPEC_DECODING=1`을 지정하세요.

```bash
SPEC_DECODING=1 bash uv/serve.sh                 # 켜기
python3 -m runner bench inkling-nvfp4 --spec on  # 측정
```

### 확인할 사항

- **BF16 원본은 8×B200에 들어가지 않습니다.** `thinkingmachines/Inkling`의 가중치는
  1773.9 GiB이며, vLLM recipe도 NVFP4 체크포인트를 기본 경로로 안내합니다.
- uv 경로에서는 `scipy`가 없으면 기동하지 않습니다. vision tower가 요구하는데 vLLM 의존성에는 없습니다.
- vLLM 0.26.0은 draft 1개만 허용합니다. Recipe의 Blackwell 설정은 8개를 지정하지만,
  이 버전에서는 `Inkling MTP currently supports exactly one speculative token` 오류가 발생합니다.

### 구성

| 항목 | 값 |
|---|---|
| 파서 | `--tool-call-parser inkling`, `--reasoning-parser inkling`, `--tokenizer-mode inkling` |
| served-model-name | `inkling-nvfp4` |
| 기동 경로 | uv, Docker (AWS DLC) |

환경변수와 플래그별 기본값은 [uv 실행 스크립트](uv/serve.sh)에서 확인할 수 있습니다.
