[English](README.md) | 한국어

# Frontier MoE 서빙 벤치마크

## 이 에셋을 만든 이유

오픈 웨이트 모델 도입을 검토하는 고객을 위해 MoE 모델 12개의 GPU 메모리 요구량과 시나리오별 처리량, 응답 시간을 비교했습니다. 이 결과로 서비스에 맞는 후보를 추리고, NVIDIA B200 8장에서 검증한 서빙 설정과 모델별 오류 해결 방법을 활용해 첫 배포의 시행착오를 줄일 수 있습니다.

- 단일 요청, 일반 대화(동시 요청 8개), 고부하(동시 요청 32개), 문서 요약, 코드 생성에서 모델별 출력 처리량 비교 ([시나리오별 벤치마크 결과](#모델-비교-결과))
- 다운로드 전에 모델별 가중치 크기와 필요한 GPU 수 확인
- 추측 디코딩 설정을 고를 때 동시 요청 수(1, 8, 32)별로 off / MTP / DSpark의 처리량과 첫 토큰 지연 비교
- 직접 배포할 때 모델별 오류 해결 방법을 참고하고 `runner current`로 서빙, 검증, 벤치마크 실행

[대상 모델](#대상-모델) | [측정 시나리오](#측정-시나리오) | [처리량](#모델-비교-결과) | [단일 요청 지연 시간](#단일-요청-지연-시간) | [시작하기](#시작하기)

## 대상 모델

| 모델 및 실행 안내 | 파라미터 (전체 / 토큰당 활성) | 가중치 (GiB / 파일 수) | 구조 | 공개일 | Hugging Face |
| --- | --- | ---: | --- | --- | --- |
| [Amazon Ergo](models/ergo-mxfp4/README_ko.md) | 1.1T / 55B | 583.1 / 65 | 64층, 로컬 어텐션과 4층마다 전역 어텐션 | 2026-12-01 | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README_ko.md) | 552B 본체 / 입력 8B, 생성 16B | 475.3 / 48 | 인과 인코더 20층과 디코더 20층, KV 캐시 압축, [Engram 메모리 196B](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) | 2026-10-17 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README_ko.md) | 594B / 17B | 576.8 / 48 | 로컬 및 전역 어텐션을 쓰는 48층 디코더, 비전 인코더 | 2026-11-12 | [thinkingmachines/Inkling-2-Small-MXFP8](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8) |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README_ko.md) | 743B / 39B | 703.7 / 141 | MLA 78층 | 2026-06-16 | [zai-org/GLM-5.2-FP8](https://huggingface.co/zai-org/GLM-5.2-FP8) |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README_ko.md) | 1.6T / 49B | 805.3 / 64 | CSA와 HCA로 KV 캐시 압축 | 2026-04-22 | [deepseek-ai/DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README_ko.md) | 1.02T / 42B | 962.4 / 34 | 전체 어텐션과 슬라이딩 윈도(128토큰) | 2026-04-27 | [XiaomiMiMo/MiMo-V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README_ko.md) | 1T / 50B | 970.3 / 175 | 선형 어텐션과 MLA | 2026-05-14 | [inclusionAI/Ring-2.6-1T](https://huggingface.co/inclusionAI/Ring-2.6-1T) |
| [Inkling-NVFP4](models/inkling-nvfp4/README_ko.md) | 975B / 41B | 551.3 / 34 | 상대 위치 어텐션과 짧은 합성곱 | 2026-07-14 | [thinkingmachines/Inkling-NVFP4](https://huggingface.co/thinkingmachines/Inkling-NVFP4) |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README_ko.md) | 550B / 55B | 1,044.1 / 225 | Transformer와 Mamba | 2026-06-03 | [nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) |
| [A.X-K2-FP8](models/ax-k2-fp8/README_ko.md) | 688B / 33B | 646.7 / 346 | MLA와 희소 게이트 어텐션(SGA) 61층 | 2026-07-28 | [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README_ko.md) | 750B / 37B | 700.4 / 39 | 일반 어텐션 78층 | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8) |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README_ko.md) | 750B / 37B | 490.2 / 53 | 일반 어텐션 78층 | 2026-07-30 | [LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4) |

## 측정 시나리오

| 시나리오 | 입력 토큰 | 출력 토큰 | 동시 요청 | 총 요청 | 확인할 항목 |
|---|---:|---:|---:|---:|---|
| S1 단일 요청 | 200 | 200 | 1 | 30 | 단일 요청의 응답 시간 |
| S2 일반 대화 | 200 | 200 | 8 | 80 | 짧은 대화 8개를 동시에 처리할 때의 처리량 |
| S3 높은 부하 | 200 | 200 | 32 | 160 | 동시 요청을 32개로 늘렸을 때의 처리량과 첫 토큰 지연 |
| S4 문서 요약 | 4,000 | 150 | 8 | 40 | 긴 문서를 읽고 짧게 답할 때의 첫 토큰 지연 |
| S5 코드 생성 | 300 | 1,000 | 8 | 40 | 긴 답변을 생성할 때의 속도와 완료 시간 |

- **실행 도구:** `vllm bench serve --backend openai-chat`
- **입력:** 랜덤 프롬프트(`--dataset-name random --seed 42`), 채팅 템플릿 적용 전 토큰 수 기준
- **출력:** 시나리오별 토큰 수로 고정(`--ignore-eos`)
- **요청 수:** 시나리오별 워밍업 요청 제외

## 모델 비교 결과

[![off, MTP, DSpark를 나란히 비교한 모델별 시나리오별 출력 처리량](images/throughput/throughput.png)](images/throughput/throughput.pdf)

**그림 1.** NVIDIA B200 8장의 출력 처리량. 추측 디코딩 off에서 고부하 처리량이 높은 모델부터 표시했습니다.

- 12개 모델 모두 **NVIDIA B200 8장**에서 측정 ([측정 보고서](reports/2026-12-02-b200.md))
- 9개 모델은 **vLLM 0.34.0** 사용 (2026-12-02 기준 [최신 정식 버전](https://github.com/vllm-project/vllm/releases/tag/v0.34.0))
- **Ergo**는 Amazon 전용 빌드, **Inkling 2종**은 vLLM 0.35 nightly 사용 ([빌드별 버전과 이미지](reports/2026-12-02-environment.json))
- 각 칸은 **off / MTP / DSpark** 순서 (`-`는 미지원)[^unsupported]
- 처리량 단위는 **tok/s**(서버 전체의 초당 출력 토큰 수)
- **S1 수치**를 클릭하면 설정별 측정 결과 확인

| 모델 | S1 단일 요청 | S2 대화 | S3 고부하 | S4 긴 입력 | S5 긴 출력 |
|---|---:|---:|---:|---:|---:|
| [Amazon Ergo](models/ergo-mxfp4/README_ko.md) | [98.0](models/ergo-mxfp4/bench-results-spec-off/) / - / [201.4](models/ergo-mxfp4/bench-results-spec-on/) | 647.4 / - / 1,023.7 | 1,858.7 / - / 2,482.3 | 523.8 / - / 741.7 | 665.7 / - / 1,280.0 |
| [DeepSeek-V4.1-Flash-1017](models/deepseek-v4.1-flash-1017/README_ko.md) | [254.5](models/deepseek-v4.1-flash-1017/bench-results-spec-off/) / - / [404.8](models/deepseek-v4.1-flash-1017/bench-results-spec-on/) | 1,461.0 / - / 1,936.0 | 3,818.3 / - / 4,158.1 | 1,100.1 / - / 1,372.8 | 1,485.7 / - / 2,294.0 |
| [Inkling-2-Small-MXFP8](models/inkling-2-small-mxfp8/README_ko.md) | [271.3](models/inkling-2-small-mxfp8/bench-results-spec-off/) / - / [359.6](models/inkling-2-small-mxfp8/bench-results-spec-on/) | 1,437.1 / - / 1,398.6 | 3,587.3 / - / 3,254.5 | 1,110.8 / - / 1,122.2 | 1,500.0 / - / 1,691.9 |
| [GLM-5.2-FP8](models/glm-5.2-fp8/README_ko.md) | [129.1](models/glm-5.2-fp8/bench-results-current-spec-off/) / [270.4](models/glm-5.2-fp8/bench-results-current-mtp/) / [219.5](models/glm-5.2-fp8/bench-results-current-dspark/) | 709.2 / 962.8 / 809.3 | 1,900.5 / 2,311.2 / 1,922.2 | 477.6 / 561.8 / 507.5 | 747.9 / 1,109.7 / 917.6 |
| [DeepSeek-V4-Pro-FP8](models/deepseek-v4-pro-fp8/README_ko.md) | [91.2](models/deepseek-v4-pro-fp8/bench-results-current-spec-off/) / [156.9](models/deepseek-v4-pro-fp8/bench-results-current-mtp/) / [167.4](models/deepseek-v4-pro-fp8/bench-results-current-dspark/) | 630.9 / 920.4 / 696.0 | 1,941.5 / 2,581.6 / 1,238.6 | 454.6 / 480.7 / 511.3 | 638.3 / 991.7 / 982.4 |
| [MiMo-V2.5-Pro-FP8](models/mimo-2.5-pro-fp8/README_ko.md) | [151.2](models/mimo-2.5-pro-fp8/bench-results-current-spec-off/) / [200.2](models/mimo-2.5-pro-fp8/bench-results-current-mtp/) / - | 764.5 / 952.4 / - | 1,980.1 / 2,236.7 / - | 494.1 / 578.8 / - | 796.3 / 1,054.5 / - |
| [Ring-2.6-1T-FP8](models/ring-2.6-1t-fp8/README_ko.md) | [83.7](models/ring-2.6-1t-fp8/bench-results-current-spec-off/) / [72.3](models/ring-2.6-1t-fp8/bench-results-current-mtp/) / - | 414.0 / 279.0 / - | 790.8 / 690.0 / - | 272.0 / 207.2 / - | 464.9 / 278.3 / - |
| [Inkling-NVFP4](models/inkling-nvfp4/README_ko.md) | [171.3](models/inkling-nvfp4/bench-results-current-spec-off/) / [233.6](models/inkling-nvfp4/bench-results-current-mtp/) / - | 1,001.3 / 1,284.1 / - | 2,869.4 / 3,475.3 / - | 702.7 / 800.8 / - | 998.2 / 1,370.2 / - |
| [Nemotron-3-Ultra-BF16](models/nemotron-3-ultra-bf16/README_ko.md) | [173.0](models/nemotron-3-ultra-bf16/bench-results-current-spec-off/) / [346.4](models/nemotron-3-ultra-bf16/bench-results-current-mtp/) / - | 848.6 / 1,252.4 / - | 2,081.0 / 3,003.0 / - | 548.8 / 719.8 / - | 976.6 / 2,499.3 / - |
| [A.X-K2-FP8](models/ax-k2-fp8/README_ko.md) | [53.6](models/ax-k2-fp8/bench-results-current-spec-off/) / - / [87.6](models/ax-k2-fp8/bench-results-current-dspark/) | 295.8 / - / 316.9 | 992.2 / - / 576.0 | 164.2 / - / 270.9 | 331.9 / - / 380.2 |
| [K-EXAONE-2.0-FP8](models/k-exaone-2.0-fp8/README_ko.md) | [84.4](models/k-exaone-2.0-fp8/bench-results-current-spec-off/) / [77.6](models/k-exaone-2.0-fp8/bench-results-current-mtp/) / - | 469.1 / 407.1 / - | 1,305.8 / 1,172.1 / - | 243.0 / 295.4 / - | 501.6 / 392.3 / - |
| [K-EXAONE-2.0-NVFP4](models/k-exaone-2.0-nvfp4/README_ko.md) | [175.6](models/k-exaone-2.0-nvfp4/bench-results-current-spec-off/) / [240.6](models/k-exaone-2.0-nvfp4/bench-results-current-mtp/) / - | 966.0 / 793.2 / - | 2,699.9 / 1,565.2 / - | 704.1 / 683.7 / - | 1,070.6 / 1,142.3 / - |

[^unsupported]: `-`는 해당 vLLM 환경에서 미지원입니다. 모델에 맞는 공개 초안이 없는 경우도 포함합니다. [Inkling-NVFP4](https://huggingface.co/RadixArk/Inkling-DSpark-Preview)와 [K-EXAONE 2.0](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-DSpark#vllm)의 DSpark는 SGLang용입니다.

- DeepSeek-V4-Pro의 DSpark는 같은 본체에 초안을 포함한 [별도 체크포인트](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark)를 사용합니다.
- K-EXAONE FP8의 S4 처리량(추측 디코딩 off)은 첫 실행 243.0 tok/s, 재측정 379.4 tok/s입니다. [두 실행의 결과](reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)
- DeepSeek-V4.1-Flash-1017은 S3에서 DSpark를 켜면 처리량이 8.9% 늘었고 첫 토큰 지연 p95는 189.4 ms에서 1,345.3 ms로 늘었습니다. [지연 시간](reports/2026-12-02-b200.md#지연-시간-ms)
- MTP 실행에는 [Ring의 선형 어텐션 수정](models/ring-2.6-1t-fp8/README_ko.md)과 [Inkling-NVFP4의 BF16 초안 로딩 수정](models/inkling-nvfp4/README_ko.md)을 적용했습니다.
- MTP 초안 채택 수(채택/제안): Ring-2.6-1T-FP8 37/117,352, K-EXAONE-2.0-FP8 2/117,354.

## 단일 요청 지연 시간

- 측정 조건: 모델과 디코딩 설정별로 워밍업 후 요청 30건을 한 번에 하나씩 처리
- 입력: 목표 200토큰, 채팅 템플릿 적용 후 모델별 208~451토큰. 출력: 200토큰 고정
- **TTFT**: 요청 시작부터 첫 토큰을 받기까지 걸린 시간
- **ITL**: 스트리밍 응답에서 연속된 두 청크가 도착하는 시간 간격. 한 청크에 여러 토큰이 포함될 수 있음
- **E2EL**: 요청 시작부터 전체 응답을 받기까지 걸린 시간
- 집계: TTFT와 E2EL은 요청 30건의 값, ITL은 30건에서 수집한 모든 청크 간격으로 P50/P95/P99 계산

**off** | [MTP](images/latency/mtp.md) | [DSpark](images/latency/dspark.md)

[![추측 디코딩 off에서 측정한 단일 요청의 TTFT, ITL, E2EL P50/P95/P99](images/latency/off.png)](images/latency/latency.pdf)

**그림 2.** 단일 요청 지연 시간(ms). 추측 디코딩 off에서 E2EL 중앙값이 낮은 모델부터 표시했습니다. 같은 지표는 세 설정에서 축 범위가 같습니다.

표의 각 칸은 **off / MTP / DSpark** 순서입니다. 단위는 ms이며, 값이 작을수록 빠릅니다. `-`는 미지원입니다.[^unsupported]

<!-- latency tables -->

### 첫 토큰 지연 (TTFT)

| 모델 | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | [52.2](models/ergo-mxfp4/bench-results-spec-off/s1-single.json) / - / [46.0](models/ergo-mxfp4/bench-results-spec-on/s1-single.json) | 58.5 / - / 48.7 | 59.6 / - / 55.4 |
| DeepSeek-V4.1-Flash-1017 | [22.1](models/deepseek-v4.1-flash-1017/bench-results-spec-off/s1-single.json) / - / [23.5](models/deepseek-v4.1-flash-1017/bench-results-spec-on/s1-single.json) | 24.7 / - / 24.4 | 25.7 / - / 25.7 |
| Inkling-2-Small-MXFP8 | [32.4](models/inkling-2-small-mxfp8/bench-results-spec-off/s1-single.json) / - / [39.5](models/inkling-2-small-mxfp8/bench-results-spec-on/s1-single.json) | 34.0 / - / 41.0 | 35.5 / - / 41.2 |
| GLM-5.2-FP8 | [32.6](models/glm-5.2-fp8/bench-results-current-spec-off/s1-single.json) / [38.3](models/glm-5.2-fp8/bench-results-current-mtp/s1-single.json) / [38.4](models/glm-5.2-fp8/bench-results-current-dspark/s1-single.json) | 33.6 / 41.2 / 39.2 | 50.0 / 57.5 / 45.7 |
| DeepSeek-V4-Pro-FP8 | [37.6](models/deepseek-v4-pro-fp8/bench-results-current-spec-off/s1-single.json) / [45.2](models/deepseek-v4-pro-fp8/bench-results-current-mtp/s1-single.json) / [38.5](models/deepseek-v4-pro-fp8/bench-results-current-dspark/s1-single.json) | 43.1 / 46.2 / 46.7 | 49.6 / 56.7 / 46.8 |
| MiMo-V2.5-Pro-FP8 | [52.4](models/mimo-2.5-pro-fp8/bench-results-current-spec-off/s1-single.json) / [57.2](models/mimo-2.5-pro-fp8/bench-results-current-mtp/s1-single.json) / - | 54.9 / 59.1 / - | 57.8 / 59.4 / - |
| Ring-2.6-1T-FP8 | [204.4](models/ring-2.6-1t-fp8/bench-results-current-spec-off/s1-single.json) / [210.8](models/ring-2.6-1t-fp8/bench-results-current-mtp/s1-single.json) / - | 225.0 / 221.9 / - | 229.2 / 236.4 / - |
| Inkling-NVFP4 | [30.9](models/inkling-nvfp4/bench-results-current-spec-off/s1-single.json) / [32.8](models/inkling-nvfp4/bench-results-current-mtp/s1-single.json) / - | 32.8 / 35.1 / - | 34.1 / 35.1 / - |
| Nemotron-3-Ultra-BF16 | [34.8](models/nemotron-3-ultra-bf16/bench-results-current-spec-off/s1-single.json) / [41.6](models/nemotron-3-ultra-bf16/bench-results-current-mtp/s1-single.json) / - | 35.7 / 42.5 / - | 38.3 / 43.0 / - |
| A.X-K2-FP8 | [252.0](models/ax-k2-fp8/bench-results-current-spec-off/s1-single.json) / - / [260.9](models/ax-k2-fp8/bench-results-current-dspark/s1-single.json) | 256.7 / - / 263.9 | 260.9 / - / 269.2 |
| K-EXAONE-2.0-FP8 | [188.8](models/k-exaone-2.0-fp8/bench-results-current-spec-off/s1-single.json) / [189.5](models/k-exaone-2.0-fp8/bench-results-current-mtp/s1-single.json) / - | 198.2 / 204.7 / - | 199.3 / 217.0 / - |
| K-EXAONE-2.0-NVFP4 | [119.0](models/k-exaone-2.0-nvfp4/bench-results-current-spec-off/s1-single.json) / [115.5](models/k-exaone-2.0-nvfp4/bench-results-current-mtp/s1-single.json) / - | 129.2 / 118.9 / - | 135.2 / 121.3 / - |

### 스트리밍 청크 간격 (ITL)

| 모델 | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | 9.97 / - / 12.47 | 10.05 / - / 12.74 | 10.11 / - / 12.87 |
| DeepSeek-V4.1-Flash-1017 | 3.83 / - / 5.09 | 3.88 / - / 5.99 | 7.68 / - / 7.67 |
| Inkling-2-Small-MXFP8 | 3.57 / - / 5.72 | 3.67 / - / 5.93 | 7.16 / - / 6.11 |
| GLM-5.2-FP8 | 7.62 / 10.26 / 10.09 | 7.73 / 10.52 / 10.61 | 15.26 / 10.68 / 10.90 |
| DeepSeek-V4-Pro-FP8 | 10.72 / 12.46 / 13.37 | 11.20 / 12.60 / 13.55 | 21.80 / 13.13 / 15.00 |
| MiMo-V2.5-Pro-FP8 | 6.41 / 8.09 / - | 6.46 / 8.15 / - | 12.78 / 8.64 / - |
| Ring-2.6-1T-FP8 | 11.13 / 13.04 / - | 11.20 / 13.11 / - | 33.40 / 39.15 / - |
| Inkling-NVFP4 | 5.74 / 6.62 / - | 5.92 / 6.81 / - | 5.96 / 6.90 / - |
| Nemotron-3-Ultra-BF16 | 5.62 / 9.13 / - | 11.23 / 9.52 / - | 11.27 / 9.99 / - |
| A.X-K2-FP8 | 17.48 / - / 21.56 | 17.55 / - / 21.88 | 18.03 / - / 22.24 |
| K-EXAONE-2.0-FP8 | 10.94 / 11.96 / - | 11.04 / 12.06 / - | 13.07 / 16.76 / - |
| K-EXAONE-2.0-NVFP4 | 5.10 / 5.52 / - | 5.20 / 5.66 / - | 7.68 / 10.78 / - |

### 전체 응답 시간 (E2EL)

| 모델 | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Amazon Ergo | 2,037.7 / - / 969.9 | 2,043.5 / - / 1,283.3 | 2,053.9 / - / 1,382.9 |
| DeepSeek-V4.1-Flash-1017 | 785.4 / - / 479.4 | 789.3 / - / 586.5 | 793.9 / - / 637.1 |
| Inkling-2-Small-MXFP8 | 736.6 / - / 532.3 | 740.2 / - / 726.4 | 743.3 / - / 763.5 |
| GLM-5.2-FP8 | 1,547.1 / 748.4 / 865.0 | 1,558.9 / 945.2 / 1,211.5 | 1,570.0 / 1,024.4 / 1,315.3 |
| DeepSeek-V4-Pro-FP8 | 2,192.0 / 1,283.1 / 1,228.9 | 2,199.6 / 1,343.2 / 1,421.9 | 2,206.4 / 1,351.1 / 1,458.3 |
| MiMo-V2.5-Pro-FP8 | 1,321.8 / 995.5 / - | 1,324.4 / 1,059.6 / - | 1,328.3 / 1,120.0 / - |
| Ring-2.6-1T-FP8 | 2,386.0 / 2,767.2 / - | 2,406.3 / 2,783.0 / - | 2,411.3 / 2,795.3 / - |
| Inkling-NVFP4 | 1,166.8 / 855.3 / - | 1,170.8 / 921.4 / - | 1,174.6 / 933.0 / - |
| Nemotron-3-Ultra-BF16 | 1,154.2 / 575.5 / - | 1,157.1 / 643.0 / - | 1,173.4 / 727.5 / - |
| A.X-K2-FP8 | 3,732.4 / - / 2,203.9 | 3,737.9 / - / 2,687.1 | 3,741.6 / - / 3,082.5 |
| K-EXAONE-2.0-FP8 | 2,370.7 / 2,574.0 / - | 2,380.2 / 2,593.1 / - | 2,380.9 / 2,605.5 / - |
| K-EXAONE-2.0-NVFP4 | 1,137.0 / 837.6 / - | 1,151.4 / 895.6 / - | 1,156.3 / 908.1 / - |

<!-- end latency tables -->

## 시작하기

### Requirements

- NVIDIA B200 GPU 8장
- Linux (amd64)
- Docker 및 NVIDIA Container Toolkit

아래 명령은 저장소 루트에서 실행하세요.

### 가중치 다운로드

가중치 기본 경로는 `/opt/dlami/nvme/models`입니다. 필요한 모델을 선택합니다.

```bash
bash scripts/download.sh  # 기본 모델은 GLM-5.2-FP8
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
bash scripts/download-queue.sh XiaomiMiMo/MiMo-V2.5-Pro inclusionAI/Ring-2.6-1T  # 여러 모델을 순서대로 다운로드
```

### 서빙과 검증

`runner current`는 12개 모델 각각에 맞는 Docker 이미지를 선택합니다.

```bash
python3 -m runner list
python3 -m runner current verify glm-5.2-fp8
python3 -m runner current serve glm-5.2-fp8
```

`glm-5.2-fp8`을 원하는 모델 키로 바꾸면 됩니다. API 주소는 `http://127.0.0.1:8000/v1`입니다. 벤치마크 전에 `serve`를 `Ctrl+C`로 종료합니다.

### 벤치마크

```bash
python3 -m runner current bench glm-5.2-fp8               # 추측 디코딩 off
python3 -m runner current bench glm-5.2-fp8 --use-mtp     # 내장 MTP
python3 -m runner current bench glm-5.2-fp8 --use-dspark  # 외부 DSpark 초안
python3 -m runner overview --current                     # 12월 결과 비교
```

- **추측 디코딩 옵션** (`serve`, `verify`, `bench` 공통)
  - 기본값은 off
  - 켜려면 `--use-mtp`와 `--use-dspark` 중 하나만 지정
- **DSpark 다운로드:** Ergo, GLM-5.2, A.X-K2는 각각 `Amazon-FMR/Ergo-dspark`, `RedHatAI/GLM-5.2-speculator.dspark`, `skt/A.X-K2-DSpark`를 추가로 받습니다. DeepSeek-V4-Pro는 `deepseek-ai/DeepSeek-V4-Pro-DSpark`를 받습니다. 예: `MODEL_ID=RedHatAI/GLM-5.2-speculator.dspark bash scripts/download.sh`.
- **결과 경로:** 기존 모델의 새 결과는 `models/<모델 키>/bench-results-current-{mtp,dspark}/`에 저장합니다. 신규 3개의 기존 DSpark 결과는 `bench-results-spec-on/`에 있습니다.

### 다운로드 전 GPU 메모리 확인

```bash
python3 -m runner estimate https://huggingface.co/skt/A.X-K2
python3 -m runner estimate  # 모델을 직접 입력하는 대화형 모드
```

- `min` = 가중치를 올리는 데 필요한 최소 GPU 수
- `free` = 남는 GPU 메모리 합계(GiB). `min`이 범위면 작은 값 기준
- `AWS EC2 instance` = 필요한 GPU 수를 갖춘 가장 작은 단일 EC2 인스턴스. `min`이 범위면 큰 값 기준

[계산 방법](guides/hbm-budget-estimation.md)

![A.X-K2와 DeepSeek-V4-Flash의 GPU 수, 남는 메모리, EC2 인스턴스를 보여 주는 runner estimate 실행 화면](images/estimate.png)

## 실행 환경과 가이드

- **벤치마크 기본 설정** (텐서 병렬 8, 문맥 한도 16,384토큰, 최대 동시 시퀀스 32개) [이미지와 의존성](reports/2026-12-02-environment.json)
- [Docker 시작 오류와 벤치마크 결과 점검](troubleshooting/README.md)
- [2026년 8월 10일 벤치마크 보고서](reports/2026-08-10-b200.md)

## 라이선스

코드, 문서, 측정 결과에는 [MIT 라이선스](LICENSE)가 적용됩니다. 체크포인트는 배포처의 라이선스를 따릅니다. 이 저장소에는 저자가 직접 측정한 결과를 담았습니다.
