# 다운로드 전에 HBM 예산을 확인하는 방법

`runner estimate`는 Hugging Face의 가중치 파일 크기로 필요한 GPU 수와 남는 메모리를 계산합니다. 다운로드 전에 실행할 수 있습니다. [실행 화면](../images/estimate.png)

## 요약

| 하려던 것 | 결과 |
|---|---|
| `RedHatAI/Kimi-K3-NVFP4`를 8×B200에 서빙 | **불가.** 가중치 1,533.0 GiB. 아래 조건에서 B200 8장은 약 271~355 GiB 부족합니다. B300은 7장으로 계산됩니다. |
| NVFP4가 원본보다 작을 것이라는 예상 | 원본 `moonshotai/Kimi-K3`가 이미 4-bit(MXFP4)이며, NVFP4 변환본은 79.3 GiB 더 큽니다 |

Kimi-K3 원본은 이미 4비트입니다. NVFP4 변환본은 더 작은 그룹마다 스케일을 저장해 파일이 커졌습니다.

## 계산 방법

`safetensors` 파일 크기의 합이 곧 HBM에 올라갈 가중치 크기입니다.
API가 파일 크기를 알려주므로 다운로드가 필요 없습니다.

```bash
python3 -m runner estimate RedHatAI/Kimi-K3-NVFP4
python3 -m runner estimate https://huggingface.co/RedHatAI/Kimi-K3-NVFP4   # URL도 됩니다
python3 -m runner estimate                                                # 대화형
```

```
RedHatAI/Kimi-K3-NVFP4
weights  1,533.0 GiB  [lookup]  83 shards, U8 2722.7B, BF16 57.2B, F32 0.0B

GPU                       per GPU    min  AWS EC2 instance                 free   free @8  verdict
-------------------------------------------------------------------------------------------------------
L40S 48GB *                  44.8     >8  -                              -1,233         -  NO
RTX 6000 Pro Blackwell       97.5     >8  -                                -853         -  NO
A100 80GB *                  79.7     >8  -                                -982         -  NO
H100 80GB *                  79.3     >8  -                                -984         -  NO
H200 141GB *                139.9     >8  -                                -548         -  NO
B200                        178.3     >8  -                                -271         -  NO
B300 *                      286.9      7  p6-b300.48xlarge (8 GPU)         +255      +427  OK (7 GPU)

basis    util 0.9, overhead 2.8-13.2 GiB/GPU (measured band), max 8 GPUs per node
         * is spec-derived; B200 and RTX 6000 Pro are measured
         AWS EC2 = smallest listed instance for the conservative min count
                   (availability varies by Region)
         min = fewest GPUs holding the weights, a range means the
               overhead band straddles a card. free is at the low end
         overhead is mostly from TP8; the one TP2 datapoint came out at 4.3
KV       unknown  [unverified]  MLA. 6% off on the 1 measured model of this kind
         No measured basis, so KV is left unanswered. Read the weights verdict only
```

표에는 GPU 7종별로 필요한 수량과 남는 메모리가 나옵니다. B200 8장에서는 GPU당 오버헤드 2.8 GiB를 적용하면 약 271 GiB, 13.2 GiB를 적용하면 약 355 GiB가 부족합니다.

`AWS EC2 instance`는 `min` 범위의 보수적인 상한을 수용하는 가장 작은 실제 단일 인스턴스
SKU입니다. G7e는 1/2/4/8 GPU 구성이 있어 RTX PRO 6000 2장이면 `g7e.12xlarge`, 3~4장이면
`g7e.24xlarge`를 표시합니다. G6e는 1/4/8 GPU 구성만 있고 2-GPU SKU는 없으므로 L40S 2장이
필요해도 `g6e.12xlarge (4 GPU)`가 표시됩니다. P5e처럼 중간 크기가 없는 제품군은 이론상
최소 장수보다 큰 8-GPU 인스턴스가 표시될 수 있습니다. 리전별 제공 여부는 별도 확인해야 합니다.

`*`는 GPU 사양으로 계산한 값입니다. B200과 RTX 6000 Pro는 서버에서 확인했습니다. B200 한 장에서 `nvidia-smi`는 179.06 GiB, vLLM은 178.34 GiB를 표시했습니다.

8월에 B200에서 확인한 모델 9개와 RTX 6000 Pro에서 확인한 모델 1개를 기준으로, 계산한 KV 캐시 용량은 서버가 보고한 값과 최대 0.29% 차이가 났습니다.

**1. `safetensors` 필드의 파라미터 수로 계산하면 4-bit 체크포인트에서 틀립니다.**
HF가 보고하는 dtype별 파라미터 수에서 4-bit 가중치는 `U8`로 집계됩니다. 실제로는
1바이트에 파라미터 2개가 들어 있으므로 dtype 폭으로 곱하면 2배가 나옵니다.

```
DeepSeek-V4-Pro  dtype 합 1491.9 GiB  vs  파일 합 805.3 GiB   (I8에 4-bit 2개씩 packing)
Kimi-K3          dtype 합 2642.3 GiB  vs  파일 합 1453.7 GiB  (U8에 4-bit 2개씩 packing)
```

`runner estimate`는 가중치 파일 크기를 합산합니다. 8월 모델 9개에서 각 벤치마크에 기록한 값과 차이는 0.1 GiB 이내였습니다.

**2. 서빙에는 가중치 외에도 메모리가 필요합니다.** KV 캐시, 활성값, 통신 버퍼와 CUDA 그래프가 메모리를 사용합니다. 9개 모델에서 가중치와 KV 캐시를 제외한 사용량은 GPU당 2.78~13.17 GiB였습니다.

**3. 가중치가 GPU에 균등 분할된다고 가정합니다.** expert 수가 GPU 수로 나뉘지 않거나
replicated 되는 텐서가 크면 GPU별 편차가 생깁니다. KV 토큰 수는 GPU당 여유로
계산합니다. TP에서 KV는 복제되지 않고 분할되며, vLLM도 KV 메모리와 토큰 수를
rank 단위로 보고합니다.

## 필요 장수는 범위로 나옵니다

이전에 실행한 모델은 기록된 메모리 사용량을 씁니다. 처음 보는 모델은 GPU당 오버헤드 범위(2.78~13.17 GiB)를 적용합니다. `2-3 GPU`는 오버헤드에 따라 2장 또는 3장이 필요하다는 뜻입니다.

DeepSeek-V4-Flash는 RTX 6000 Pro 2장에서 실행됐고 오버헤드는 GPU당 4.26 GiB였습니다.

```
deepseek-ai/DeepSeek-V4-Flash-0731
weights  155.4 GiB  [lookup]  48 shards, I8 296.4B, F8_E4M3 6.3B, BF16 1.5B, F32 0.0B

GPU                       per GPU    min  AWS EC2 instance                 free       KV @2  concurrent  verdict
---------------------------------------------------------------------------------------------------------------------
L40S 48GB *                  44.8      5  g6e.48xlarge (8 GPU)              +29           -           -  OK (5 GPU)
RTX 6000 Pro Blackwell       97.5      2  g7e.12xlarge (2 GPU)              +15     300,646        2.3x  OK (2 GPU)
A100 80GB *                  79.7      3  p4de.24xlarge (8 GPU)             +52           -           -  OK (3 GPU)
H100 80GB *                  79.3      3  p5.48xlarge (8 GPU)               +51           -           -  OK (3 GPU)
H200 141GB *                139.9      2  p5e.48xlarge (8 GPU)              +93   1,818,311       13.9x  OK (2 GPU)
B200                        178.3      1  p6-b200.48xlarge (8 GPU)           +4   3,194,232       24.4x  OK (1 GPU)
B300 *                      286.9      1  p6-b300.48xlarge (8 GPU)         +104   7,080,027       54.0x  OK (1 GPU)
```

예상 KV 캐시는 300,646토큰, 서버가 보고한 값은 301,529토큰이었습니다. 차이는 0.29%입니다.

## RTX 6000 Pro에서 확인한 메모리

| 항목 | 전 | 후 | 차이 |
|---|---|---|---|
| RTX 6000 Pro usable | 95.2 GiB (사양 추정) | **97.5 GiB (서버에서 확인)** | 2.7 GiB 낮게 잡고 있었음 |
| TP2 오버헤드 | 없음 (TP8만 9건) | **4.26 GiB/GPU** | TP2 기준 추가 |

RTX 6000 Pro는 `nvidia-smi`가 97.9 GiB를 보고합니다. 사양 기반 추정이 2.7 GiB 낮았고,
이것이 나머지 `*` 표시 행에서 기대할 오차의 크기입니다.

## GPU 수에 따른 KV 캐시 용량

GQA는 KV를 kv head로 분할하므로 GPU당 bytes/token이 TP 크기에 따라 달라집니다.
그래서 표의 KV 컬럼은 그 값을 측정한 장수로 이름이 붙고(`KV @2`, `KV @8`),
측정한 수보다 GPU가 더 필요한 행에는 `-`를 표시합니다.

## 모델 구조에 따른 KV 캐시 오차

가중치와 달리 KV는 API에서 조회할 수 없습니다. config 기반 계산을 9개 모델에서 검증한 결과,
architecture에 따라 서버가 보고한 값의 **0.13배에서 2.52배**로 추정됐습니다.

| 아키텍처 | 측정값 대비 | 처리 |
|---|---|---|
| hybrid sliding-window (3개) | 1.000배 | 계산 신뢰 가능 |
| MLA (1개) | 1.062배 | 6% 오차 |
| hybrid Mamba (1개) | 1.080배 | 8% 오차 |
| MLA + sparse indexer (1개) | 1.177배 | 18% 오차 |
| MLA + linear attention (1개) | **0.127배** | 숫자를 내지 않습니다 |
| sliding-window + sconv (1개) | **2.521배** | 숫자를 내지 않습니다 |

`runner estimate`는 세 등급으로 결과를 표시합니다. 측정 기록이 있으면 그 값을 사용하고,
없으면 architecture별 오차 이력을 함께 표시합니다. 오차가 큰 두 계열이 감지되면 KV 값을
제공하지 않습니다.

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
| 실제 파일 크기 합계 | 1453.7 GiB | 1533.0 GiB |

파일 크기 차이 79.3 GiB가 스케일 증가분 계산값 79.2 GiB와 일치합니다.
두 체크포인트의 `U8` 파라미터 수가 2,722,740,830,208로 완전히 동일한 것도 같은 근거입니다.
가중치는 건드리지 않고 스케일 해상도만 올렸다는 뜻입니다.

Blackwell은 NVFP4 연산을 지원합니다. 이 체크포인트는 가중치만 1,533.0 GiB여서 B200 8장의 메모리를 넘습니다.

## B200 8장에 들어가는 체크포인트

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

이 구성은 HBM 용량이 부족해 실행할 수 없습니다.

## `--cpu-offload-gb`를 쓰지 않은 이유

CPU로 옮긴 expert 가중치는 추론 중 PCIe를 거칩니다. 이 벤치마크에서는 가중치를 GPU에 올리는 조건으로 비교했습니다.

## 참고

- [AWS EC2 Accelerated Computing instance specifications](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html) (G6e/G7e/P4/P5/P6 GPU 종류와 장수별 인스턴스 사양)
- [RedHatAI/Kimi-K3-NVFP4](https://huggingface.co/RedHatAI/Kimi-K3-NVFP4) (모델 카드, `--load-format instanttensor`와 `--reasoning-parser kimi_k3` 요구)
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (원본, MXFP4)
- [Deploying Kimi K3 on Amazon SageMaker HyperPod and Amazon EKS](https://aws.amazon.com/blogs/machine-learning/deploying-kimi-k3-on-amazon-sagemaker-hyperpod-and-amazon-eks/) (`ml.p6-b300.48xlarge` 8×B300 명시)
- [deepseek-v4-flash-serving-guide](https://github.com/daekeun-ml/deepseek-v4-flash-serving-guide) (RTX 6000 Pro 2장 측정 기록. vLLM 0.25.0이라 이 저장소의 0.26.0과 버전이 다릅니다)
- 기동에 성공한 뒤 겪는 문제는 [uv-native-setup-b200.md](../troubleshooting/uv-native-setup-b200.md), 측정 신뢰성은 [benchmark-integrity.md](../troubleshooting/benchmark-integrity.md)에 있습니다.
