# 다운로드 전에 HBM 예산을 확인하는 방법

가중치를 1.5 TB 내려받은 뒤 HBM이 부족하다는 사실을 확인하면 시간과 대역폭을 낭비하게 됩니다.
Hugging Face API에서 파일 크기를 조회할 수 있으므로 다운로드 전에 수용 가능 여부를 확인하세요.

이 문서는 그 방법과, 그 판정에 걸려 이 저장소에서 제외한 체크포인트를 기록합니다.

## 요약

| 하려던 것 | 결과 |
|---|---|
| `RedHatAI/Kimi-K3-NVFP4`를 8×B200에 서빙 | **불가.** 가중치 1533.0 GiB로 8장을 다 써도 355 GiB 모자랍니다 (B300 7장에서는 가능) |
| NVFP4가 원본보다 작을 것이라는 예상 | 원본 `moonshotai/Kimi-K3`가 이미 4-bit(MXFP4)이며, NVFP4 변환본은 79.3 GiB 더 큽니다 |

"NVFP4 = 용량 절감"은 원본이 BF16이나 FP8일 때만 성립합니다. 원본이 이미 4-bit면
NVFP4 변환의 목적은 용량이 아니라 Blackwell 텐서 코어 활용입니다.

## 판정 절차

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

GPU 7종을 한 번에 판정하고, 몇 장이 필요한지와 남는 메모리를 함께 보여줍니다.
Kimi-K3-NVFP4는 B300 7장에서만 들어갑니다. B200은 8장을 다 써도 355 GiB 모자랍니다.

`AWS EC2 instance`는 `min` 범위의 보수적인 상한을 수용하는 가장 작은 실제 단일 인스턴스
SKU입니다. G7e는 1/2/4/8 GPU 구성이 있어 RTX PRO 6000 2장이면 `g7e.12xlarge`, 3~4장이면
`g7e.24xlarge`를 표시합니다. G6e는 1/4/8 GPU 구성만 있고 2-GPU SKU는 없으므로 L40S 2장이
필요해도 `g6e.12xlarge (4 GPU)`가 표시됩니다. P5e처럼 중간 크기가 없는 제품군은 이론상
최소 장수보다 큰 8-GPU 인스턴스가 표시될 수 있습니다. 리전별 제공 여부는 별도 확인해야 합니다.

`*` 표시는 사양 기반 추정치입니다. B200과 RTX 6000 Pro는 실측입니다. B200은 `nvidia-smi`가
GPU당 183,359 MiB(179.06 GiB)를 보고하는데 vLLM은 178.34 GiB를 봅니다. 0.4% 예약이고,
나머지 GPU는 같은 비율을 적용했습니다.

이 저장소에서 서빙한 9개 체크포인트는 모두 B200 8장에 들어갔지만 Kimi-K3 계열은
HBM이 부족했습니다. 실측 테이블에 있는 모델은 KV 토큰 수를 **오차 0.29% 이내로** 재현합니다.
검증 대상은 10건이고 하드웨어 2종(B200, RTX 6000 Pro), TP 2종, vLLM 3버전을 아우릅니다.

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

**3. 가중치가 GPU에 균등 분할된다고 가정합니다.** expert 수가 GPU 수로 나뉘지 않거나
replicated 되는 텐서가 크면 GPU별 편차가 생깁니다. KV 토큰 수는 GPU당 여유로
계산합니다. TP에서 KV는 복제되지 않고 분할되며, vLLM도 KV 메모리와 토큰 수를
rank 단위로 보고합니다.

## 필요 장수는 범위로 나옵니다

오버헤드가 모델마다 2.78~13.17 GiB로 4.7배 갈리고(중위 5.3), 그 폭이 GPU 한 장을
가르는 경우가 있습니다. 그래서 실측 테이블에 없는 모델은 장수를 범위로 답합니다.
`2-3 GPU`는 오버헤드가 낮으면 2장, 높으면 3장이라는 뜻이고 `free`는 낮은 쪽 기준입니다.

실측 반례를 반영해 이 표기를 수정했습니다. 처음에는 상한(13.2 GiB)만 적용해 DeepSeek-V4-Flash가
3장이 필요하다고 답했는데, RTX 6000 Pro 2장에서 서빙한 사례가 나왔습니다. 그 구성을
실측으로 넣어보니 오버헤드가 **4.26 GiB**로 밴드 하단이었습니다.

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

추정한 KV 300,646 토큰과 동시 요청 2.3배는 실측값(301,529 토큰, 2.30배)과
0.29% 차이였습니다.

## 추정치 두 항목을 실측값으로 갱신했습니다

이 반례가 추정치 두 개를 실측으로 교체했습니다.

| 항목 | 전 | 후 | 차이 |
|---|---|---|---|
| RTX 6000 Pro usable | 95.2 GiB (사양 추정) | **97.5 GiB (실측)** | 2.7 GiB 낮게 잡고 있었음 |
| TP2 오버헤드 | 없음 (TP8만 9건) | **4.26 GiB/GPU** | 밴드 하단 확인 |

RTX 6000 Pro는 `nvidia-smi`가 97.9 GiB를 보고합니다. 사양 기반 추정이 2.7 GiB 낮았고,
이것이 나머지 `*` 표시 행에서 기대할 오차의 크기입니다.

## KV는 측정한 TP에서만 답합니다

GQA는 KV를 kv head로 분할하므로 GPU당 bytes/token이 TP 크기에 따라 달라집니다.
그래서 표의 KV 컬럼은 그 값을 측정한 장수로 이름이 붙고(`KV @2`, `KV @8`),
그보다 많은 장수가 필요한 GPU 행은 숫자 대신 `-`가 나옵니다. 외삽하지 않습니다.

## 검증되지 않은 architecture에는 KV 추정값을 표시하지 않습니다

가중치와 달리 KV는 API에서 조회할 수 없습니다. config 기반 계산을 9개 모델에서 검증한 결과,
architecture에 따라 실측값의 **0.13배에서 2.52배**로 추정됐습니다.

| 아키텍처 | 실측 대비 | 처리 |
|---|---|---|
| hybrid sliding-window (3개) | 1.000배 | 계산 신뢰 가능 |
| MLA (1개) | 1.062배 | 6% 오차 |
| hybrid Mamba (1개) | 1.080배 | 8% 오차 |
| MLA + sparse indexer (1개) | 1.177배 | 18% 오차 |
| MLA + linear attention (1개) | **0.127배** | 숫자를 내지 않습니다 |
| sliding-window + sconv (1개) | **2.521배** | 숫자를 내지 않습니다 |

`runner estimate`는 세 등급으로 결과를 표시합니다. 실측 테이블에 있으면 해당 값을 사용하고,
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

이 구성은 HBM 용량이 부족해 실행할 수 없습니다.

## `--cpu-offload-gb`를 쓰지 않은 이유

100 GiB를 호스트 RAM으로 밀어내면 기동 자체는 가능합니다(RAM 1996 GiB).
하지만 offload된 expert는 토큰마다 PCIe를 왕복하므로, 이 저장소의 5개 시나리오에서
다른 체크포인트와 같은 축으로 비교할 수 있는 수치가 나오지 않습니다.
기동 가능성만 증명하고 벤치마크 표에는 올릴 수 없는 결과가 되므로 측정하지 않았습니다.

## 참고

- [AWS EC2 Accelerated Computing instance specifications](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html) (G6e/G7e/P4/P5/P6 GPU 종류와 장수별 인스턴스 사양)
- [RedHatAI/Kimi-K3-NVFP4](https://huggingface.co/RedHatAI/Kimi-K3-NVFP4) (모델 카드, `--load-format instanttensor`와 `--reasoning-parser kimi_k3` 요구)
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) (원본, MXFP4)
- [Deploying Kimi K3 on Amazon SageMaker HyperPod and Amazon EKS](https://aws.amazon.com/blogs/machine-learning/deploying-kimi-k3-on-amazon-sagemaker-hyperpod-and-amazon-eks/) (`ml.p6-b300.48xlarge` 8×B300 명시)
- [deepseek-v4-flash-serving-guide](https://github.com/daekeun-ml/deepseek-v4-flash-serving-guide) (RTX 6000 Pro 2장 실측 출처. vLLM 0.25.0이라 이 저장소의 0.26.0과 버전이 다릅니다)
- 기동에 성공한 뒤 겪는 문제는 [uv-native-setup-b200.md](../troubleshooting/uv-native-setup-b200.md), 측정 신뢰성은 [benchmark-integrity.md](../troubleshooting/benchmark-integrity.md)에 있습니다.
