# 다운로드 전 GPU 메모리 확인

`runner estimate`는 체크포인트 가중치를 올리는 데 필요한 GPU 수와 남는 메모리를 계산합니다. 모델을 다운로드하거나 Docker 서버를 시작하기 전에 실행하세요.

```bash
python3 -m runner estimate skt/A.X-K2 --ctx 16384
python3 -m runner estimate https://huggingface.co/RedHatAI/Kimi-K3-NVFP4
python3 -m runner estimate  # 모델을 직접 입력하는 대화형 모드
```

![A.X-K2와 DeepSeek-V4-Flash의 GPU 메모리 추정 결과](../images/estimate.png)

## 결과 읽기

| 항목 | 의미 |
|---|---|
| `weights` | Hugging Face 체크포인트의 가중치 파일 크기 합계(GiB) |
| `min` | 가중치에 필요한 최소 GPU 수. `2-3`은 런타임 메모리 사용량에 따라 2장 또는 3장이 필요하다는 뜻 |
| `free` | `min`개 GPU에서 가중치와 런타임 몫을 제외한 메모리 합계(GiB). `min`이 범위면 작은 값 기준 |
| `AWS EC2 instance` | 필요한 GPU 수를 충족하는 가장 작은 단일 인스턴스. `min`이 범위면 큰 값 기준 |
| `KV @2`, `KV @8` | 표시된 텐서 병렬 크기에서 KV 캐시에 저장할 수 있는 예상 토큰 수 |
| `concurrent` | 예상 KV 토큰 수를 `--ctx`로 나눈 값. 지정한 길이의 요청 몇 개를 캐시에 담을 수 있는지 표시 |
| `free @8` | 모델별 KV 측정 기록이 없을 때 표시하는 GPU 8장의 여유 메모리(GiB) |

- 가중치는 `safetensors` 파일 크기로 계산합니다. 4비트 가중치는 1바이트에 파라미터 2개를 담을 수 있어 dtype별 개수만으로는 파일 크기를 알기 어렵습니다.
- 가중치와 KV 캐시 외에도 활성값, 통신 버퍼, CUDA 그래프가 메모리를 사용합니다. 모델별 사용량을 모르면 GPU당 2.8~13.2 GiB 범위를 적용합니다.
- GPU 이름의 `*`는 제품 사양을 바탕으로 한 추정값입니다. B200과 RTX 6000 Pro에는 서버에서 확인한 용량을 사용합니다.
- 가중치는 GPU에 균등하게 나눈다고 가정합니다. GPU별 전문가 수나 복제 텐서 크기가 다르면 실제 여유 메모리도 달라집니다.
- EC2 인스턴스는 GPU를 개별 장수로 구매할 때와 구성이 다릅니다. RTX PRO 6000 2장에는 `g7e.12xlarge`(2장), L40S 2장에는 `g6e.12xlarge`(4장)가 표시됩니다. [EC2 인스턴스 사양](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)

## KV 캐시와 현재 서빙 설정

`--ctx 16384`는 현재 벤치마크의 문맥 한도에 맞춘 예시입니다. 모델별 KV 예상치는 보정 파일에 기록된 GPU 수, KV 정밀도, 메모리 사용률을 기준으로 계산합니다. [보정 데이터](../runner/calibration.json)

- B200 보정값은 2026년 8월 기록입니다. 현재 Docker 환경에서 서버가 보고한 KV 용량은 결과 JSON의 `runner_meta.kv_cache_size`에서 확인하세요. [A.X-K2 예시](../models/ax-k2-fp8/bench-results-current-spec-off/s1-single.json)
- 측정 기록이 없는 모델은 가중치 기준으로 GPU 수를 추정하고 KV 토큰 수는 생략합니다. GQA, MLA, 슬라이딩 윈도 등 어텐션 구조에 따라 토큰당 KV 크기가 달라집니다.
- RTX 6000 Pro 2장에서 DeepSeek-V4-Flash의 예상 KV 용량은 300,646토큰, 서버가 보고한 용량은 301,529토큰이었습니다. [측정 환경](https://github.com/daekeun-ml/deepseek-v4-flash-serving-guide)

## Kimi-K3 체크포인트 비교

원본 Kimi-K3는 MXFP4(그룹 크기 32)입니다. NVFP4 변환본은 그룹 크기가 16이어서 스케일 개수가 두 배이고 가중치 파일 합계도 79.3 GiB 더 큽니다. [원본](https://huggingface.co/moonshotai/Kimi-K3) | [NVFP4 체크포인트](https://huggingface.co/RedHatAI/Kimi-K3-NVFP4)

| 체크포인트 | 가중치(GiB) | 형식 | B200 8장에 가중치 적재 |
|---|---:|---|---|
| `RedHatAI/Kimi-K3-FP8-BLOCK` | 2626.3 | FP8 | 불가 |
| `RedHatAI/Kimi-K3-NVFP4` | 1533.0 | NVFP4, 그룹 16 | 불가 |
| `moonshotai/Kimi-K3` | 1453.7 | MXFP4, 그룹 32 | 불가 |
| `vellum-ai/Kimi-K3-W3A16-g64` | 1202.2 | W3A16, 그룹 64 | 가능 |
| `QuantTrio/Kimi-K3-Cubic-2.5Bit` | 898.7 | 층별 2~4비트 | 가능 |
| `mgoin/Kimi-K3-pruned50` | 779.6 | 전문가 50% 제거 | 가능 |

- NVFP4 변환본은 B200 8장에서 약 271~355 GiB가 부족합니다. 같은 조건에서 B300은 최소 7장으로 계산됩니다. AWS 배포 예시는 B300 8장인 `ml.p6-b300.48xlarge`를 사용합니다. [AWS 배포 가이드](https://aws.amazon.com/blogs/machine-learning/deploying-kimi-k3-on-amazon-sagemaker-hyperpod-and-amazon-eks/)
- 표는 가중치를 GPU 메모리에 올리는 조건입니다. CPU 오프로딩 시에는 추론 중 PCIe로 전문가 가중치를 옮기는 비용이 추가됩니다.
- W3A16과 Cubic 체크포인트는 BF16 활성값을 사용합니다. `pruned50`은 전문가 수가 달라 원본과 모델 구성이 다릅니다.

[Docker로 서빙하기](../README_ko.md#시작하기) | [모델 비교 결과](../README_ko.md#모델-비교-결과)
