# 다운로드 전에 HBM 예산을 확인하는 방법

가중치를 1.5 TB 내려받은 뒤에 "안 들어간다"를 알면 시간과 대역폭이 날아갑니다.
HuggingFace API만으로 파일 크기를 정확히 알 수 있으므로 다운로드 전에 판정하는 편이 낫습니다.

이 문서는 그 방법과, 그 판정에 걸려 이 저장소에서 제외한 체크포인트를 기록합니다.

## 결론부터

| 하려던 것 | 결과 |
|---|---|
| `RedHatAI/Kimi-K3-NVFP4`를 8×B200에 서빙 | **불가.** 가중치 1533.0 GiB > vLLM이 쓸 수 있는 HBM 1426.7 GiB |
| NVFP4니까 원본보다 작을 것이라는 기대 | **틀렸습니다.** 원본 `moonshotai/Kimi-K3`가 이미 4-bit(MXFP4)이고, NVFP4 변환은 79.3 GiB 더 큽니다 |

"NVFP4 = 용량 절감"은 원본이 BF16이나 FP8일 때만 성립합니다. 원본이 이미 4-bit면
NVFP4 변환의 목적은 용량이 아니라 Blackwell 텐서 코어 활용입니다.

## 판정 절차

`safetensors` 파일 크기의 합이 곧 HBM에 올라갈 가중치 크기입니다.
API가 파일 크기를 알려주므로 다운로드가 필요 없습니다.

```bash
python3 -m runner estimate RedHatAI/Kimi-K3-NVFP4
```

```
RedHatAI/Kimi-K3-NVFP4
weights         1533.0 GiB  [lookup]  83 shards, 191.6 GiB/GPU at TP8
dtype        U8 2722.7B, BF16 57.2B, F32 0.0B
HBM             1426.7 GiB  (B200 x8, 178.34 per GPU)
usable          1284.0 GiB  at util 0.9
verdict      NO   over by 249.0 GiB on weights alone
```

GPU당 191.6 GiB가 필요한데 B200 한 장이 178.3 GiB입니다. KV 캐시를 0으로 잡아도
들어가지 않습니다.

HBM 총량이 두 가지로 나오는 것이 정상입니다. `nvidia-smi`는 GPU당 183,359 MiB
(합계 1432.5 GiB)를 보고하지만, vLLM이 KV를 잘라내는 기준은 ECC 예약 후 남는
178.34 GiB(합계 1426.7 GiB)입니다. 5.8 GiB 차이이고 `runner estimate`는 뒤쪽을 씁니다.

이 저장소가 실제로 서빙한 9개 체크포인트는 전부 `OK`로 판정되고 Kimi-K3 계열만 `NO`가
나옵니다. 게다가 실측 테이블에 있는 모델은 KV 토큰 수까지 **오차 0.19% 이내로**
재현합니다(9개 검증).

세 가지 주의점이 있습니다.

**1. `safetensors` 필드의 파라미터 수로 계산하면 4-bit 체크포인트에서 틀립니다.**
HF가 보고하는 dtype별 파라미터 수에서 4-bit 가중치는 `U8`로 집계됩니다. 실제로는
1바이트에 파라미터 2개가 들어 있으므로 dtype 폭으로 곱하면 2배가 나옵니다.

```
DeepSeek-V4-Pro  dtype 합 1491.9 GiB  vs  파일 합 805.3 GiB   (I8에 4-bit 2개씩 packing)
Kimi-K3          dtype 합 2642.3 GiB  vs  파일 합 1453.7 GiB  (U8에 4-bit 2개씩 packing)
```

그래서 `runner estimate`는 dtype이 아니라 **파일 크기 합**을 씁니다. 이 값은 이 저장소가
실측한 9개 체크포인트 전부에서 `benchmark.md`의 weights 값과 0.1 GiB 이내로 일치합니다.

**2. 가중치가 HBM에 딱 맞아도 서빙은 안 됩니다.** KV 캐시와 activation, 통신 버퍼,
CUDA 그래프가 추가로 필요합니다. 가중치와 KV를 뺀 나머지는 9개 실측에서 GPU당
2.78~13.17 GiB로 4.7배 갈리므로 상수로 두지 않고 범위로 다룹니다. 실측 테이블에 있는
모델은 그 모델이 실제로 쓴 값을 씁니다.

**3. TP8이면 가중치가 8장에 균등 분할된다고 가정합니다.** expert 수가 8로 나뉘지 않거나
replicated 되는 텐서가 크면 GPU별 편차가 생깁니다.

## KV 예산은 아키텍처에 따라 답하지 않습니다

가중치와 달리 KV는 조회할 수 없습니다. config로 계산하는 방법을 9개 실측으로 검증했더니
**오류 없이 0.13배에서 2.52배까지 틀렸습니다.**

| 아키텍처 | 실측 대비 | 처리 |
|---|---|---|
| hybrid sliding-window (3개) | 1.000배 | 계산 신뢰 가능 |
| MLA (1개) | 1.062배 | 6% 오차 |
| hybrid Mamba (1개) | 1.080배 | 8% 오차 |
| MLA + sparse indexer (1개) | 1.177배 | 18% 오차 |
| MLA + linear attention (1개) | **0.127배** | 숫자를 내지 않습니다 |
| sliding-window + sconv (1개) | **2.521배** | 숫자를 내지 않습니다 |

그래서 `runner estimate`는 세 등급으로 답합니다. 실측 테이블에 있으면 그 값을 쓰고,
없으면 아키텍처를 분류해 오차 이력을 함께 알리고, 위 두 계열이 감지되면 거부합니다.
8배 틀린 숫자를 "참고용"으로 보여주는 것보다 모른다고 답하는 편이 낫습니다.

## Kimi-K3 사례: 원본이 이미 4-bit입니다

`moonshotai/Kimi-K3`는 2.8T 파라미터인데 파일이 1453.7 GiB뿐입니다.
BF16이면 5.1 TiB, FP8이라도 2.5 TiB여야 하므로 계산이 안 맞습니다.
config를 보면 이유가 나옵니다.

```json
// moonshotai/Kimi-K3  config.json  text_config.quantization_config
{
  "format": "mxfp4-pack-quantized",
  "quant_method": "compressed-tensors",
  "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 32}}}
}
```

AWS 배포 가이드도 같은 말을 합니다: "distributed in MXFP4 (Microscaling Floating Point
4-bit) format".

`RedHatAI/Kimi-K3-NVFP4`는 이 MXFP4(group 32)를 NVFP4(group 16)로 바꾼 것입니다.
가중치 비트폭은 4-bit 그대로이고 group만 절반이 되어 **스케일 개수가 2배**가 됩니다.

| 구성 요소 | Kimi-K3 (MXFP4 g32) | Kimi-K3-NVFP4 (g16) |
|---|---|---|
| 4-bit MoE 가중치 (2722.7B param) | 1267.9 GiB | 1267.9 GiB |
| BF16 잔여 (57.2B param) | 106.5 GiB | 106.5 GiB |
| FP8 스케일 | 79.2 GiB (param/32) | **158.5 GiB** (param/16) |
| 합계 (계산) | 1453.6 GiB | 1532.9 GiB |
| 합계 (실측 파일) | 1453.7 GiB | 1533.0 GiB |

파일 크기 차이 79.3 GiB가 스케일 증가분 계산값 79.2 GiB와 일치합니다.
두 체크포인트의 `U8` 파라미터 수가 2,722,740,830,208로 완전히 동일한 것도 같은 근거입니다.
가중치는 건드리지 않고 스케일 해상도만 올렸다는 뜻입니다.

NVFP4 변환의 의도는 용량이 아닙니다. Blackwell 텐서 코어는 NVFP4를 네이티브로 처리하므로
MXFP4보다 MoE matmul이 빠르고, 원본이 요구하는 B300 8장(2145.8 GiB)에서는 79 GiB 증가가
문제되지 않습니다. B200 8장에서만 문제입니다.

## 8×B200 판정 결과

원본 요구사항은 B300 8장입니다. AWS 가이드가 `ml.p6-b300.48xlarge`를 명시합니다.
B200 8장은 원본조차 모자랍니다(1453.7 대 1426.7 GiB).

| 체크포인트 | 가중치 | 방식 | 8×B200 |
|---|---|---|---|
| `RedHatAI/Kimi-K3-FP8-BLOCK` | 2626.3 GiB | 4-bit를 FP8로 상향 | NO |
| `RedHatAI/Kimi-K3-NVFP4` | 1533.0 GiB | MXFP4 g32 → NVFP4 g16 | NO |
| `moonshotai/Kimi-K3` (원본) | 1453.7 GiB | MXFP4 g32 | NO |
| `vellum-ai/Kimi-K3-W3A16-g64` | 1202.2 GiB | W3A16 group 64 | 가능 |
| `QuantTrio/Kimi-K3-Cubic-2.5Bit` | 898.7 GiB | cubic, 레이어별 2~4bit | 가능 |
| `mgoin/Kimi-K3-pruned50` | 779.6 GiB | expert 50% pruning | 가능 (원본과 다른 모델) |

W3A16과 cubic은 activation이 BF16이라 Blackwell FP4 텐서 코어를 쓰지 못하고,
커뮤니티 양자화라 이 저장소의 다른 체크포인트와 성격이 다릅니다.
pruning은 파라미터를 실제로 제거하므로 같은 모델의 비교로 볼 수 없습니다.

vLLM 쪽 지원은 문제가 없었습니다. nightly(0.26.1rc1.dev531)에 arch가 등록되어 있습니다.

```
KimiK3ForConditionalGeneration, KimiK3MTPModel, KimiK25ForConditionalGeneration
```

막힌 것은 커널이나 코드가 아니라 HBM 용량 하나입니다.

## `--cpu-offload-gb`를 쓰지 않은 이유

100 GiB를 호스트 RAM으로 밀어내면 기동 자체는 가능합니다(RAM 1996 GiB).
하지만 offload된 expert는 토큰마다 PCIe를 왕복하므로, 이 저장소의 5개 시나리오에서
다른 체크포인트와 같은 축으로 비교할 수 있는 수치가 나오지 않습니다.
기동 가능성만 증명하고 벤치마크 표에는 올릴 수 없는 결과가 되므로 측정하지 않았습니다.

## 참고

- [RedHatAI/Kimi-K3-NVFP4](https://huggingface.co/RedHatAI/Kimi-K3-NVFP4) (모델 카드, `--load-format instanttensor`와 `--reasoning-parser kimi_k3` 요구)
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (원본, MXFP4)
- [Deploying Kimi K3 on Amazon SageMaker HyperPod and Amazon EKS](https://aws.amazon.com/blogs/machine-learning/deploying-kimi-k3-on-amazon-sagemaker-hyperpod-and-amazon-eks/) (`ml.p6-b300.48xlarge` 8×B300 명시)
- 기동에 성공한 뒤 겪는 문제는 [uv-native-setup-b200.md](../troubleshooting/uv-native-setup-b200.md), 측정 신뢰성은 [benchmark-integrity.md](../troubleshooting/benchmark-integrity.md)에 있습니다.
