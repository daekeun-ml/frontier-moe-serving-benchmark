# NVIDIA Nemotron-3-Ultra-550B-BF16 서빙 벤치마크

> **요약**: 이 저장소에서 유일한 hybrid Transformer-Mamba MoE이고, 레시피가 B200을
> 공식 검증한 유일한 모델입니다. MTP 이득이 가장 크고 손실은 가장 작습니다.
> 5개 시나리오 중 4개에서 이득이고(S5 +99.7%, S1 +70.1%), c=32에서만 -13.2%이므로
> MTP를 켜는 편이 유리합니다. 주의할 점은 `--max-num-seqs 16`(레시피 지정값)이고,
> S3(c=32)의 TTFT 2693ms는 서버 과부하가 아니라 이 상한의 결과입니다.

B200 ×8 (183 GiB, NVLink 풀메시), TP=8, `kv-cache-dtype fp8`, `max-model-len 262144`,
`max-num-seqs 16`, `gpu-memory-utilization 0.90`, `--mamba-backend triton`,
`--mamba-ssm-cache-dtype float32`, `--async-scheduling` 구성에서 실측했습니다.
플래그 근거는 [uv/serve.sh](uv/serve.sh)에 항목별로 적어두었습니다.

측정 일자 2026-08-09(재측정), vLLM 0.26.0, uv 네이티브 경로, `--no-enable-prefix-caching`.

**이 저장소에서 유일하게 레시피가 B200을 공식 검증한 모델입니다**
(`hardware: b200: verified`). 다른 모델들은 H200, B300, MI355X만 verified이고,
B200은 "요구사항은 충족하지만 목록에 없는" 구성이었습니다.

**그리고 유일한 hybrid Transformer-Mamba MoE입니다.** 다른 다섯 모델은 모두
attention 변형(MLA, sliding-window, linear+MLA, relative)이지만 이 모델은
Mamba(SSM) 레이어를 섞습니다.

용어(TTFT / TPOT / ITL / E2EL / p50, p95, p99)는
[GLM-5.2 benchmark.md](../glm-5.2-fp8/benchmark.md#용어-정의)와 같습니다.

## 결과

두 구성의 측정 조건은 같습니다(vLLM 0.26.0, uv, `--no-enable-prefix-caching`,
시나리오마다 폐기용 워밍업 런 선행).

KV 캐시가 구성별로 크게 다릅니다: MTP off에서 6,626,846, on에서 3,980,930 토큰입니다.
draft 모델(5 layer)이 BF16으로 로드되어 메모리를 상당히 차지합니다. 다른 모델은
차이가 5% 이내인데 여기만 40%가 줄어듭니다.

### MTP on (draft 5, 레시피 기본)

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 1.29 | 258.40 | 151 | 157 | 3.10 | 10.49 | 768 |
| S2. 일반 대화 (c=8) | 3.97 | 793.22 | 182 | 348 | 8.93 | 18.72 | 2031 |
| S3. 높은 부하 (c=32) | 5.42 | 1083.31 | 3159 | 3541 | 14.05 | 24.70 | 5939 |
| S4. 문서 요약 (c=8) | 4.39 | 657.91 | 374 | 844 | 9.37 | 18.34 | 1767 |
| S5. 코드 생성 (c=8) | 1.88 | **1876.31** | 178 | 304 | **3.88** | 16.09 | 4053 |

### MTP off

| 시나리오 | 요청/s | 출력 tok/s | TTFT p50 | TTFT p95 | TPOT p50 | ITL p50 | E2EL p50 |
|---|---|---|---|---|---|---|---|
| S1. 단일 사용자 | 0.76 | 151.92 | 141 | 145 | 5.91 | 5.90 | 1316 |
| S2. 일반 대화 (c=8) | 3.72 | 743.90 | 266 | 290 | 9.46 | 9.62 | 2147 |
| S3. 높은 부하 (c=32) | 6.24 | 1248.33 | 2693 | 2847 | 12.17 | 11.84 | 5111 |
| S4. 문서 요약 (c=8) | 3.69 | 553.35 | 785 | 816 | 9.31 | 9.49 | 2171 |
| S5. 코드 생성 (c=8) | 0.94 | 939.54 | 252 | 271 | 8.31 | 15.20 | 8550 |

## 분석

### MTP 이득이 이 저장소에서 가장 크고 손실은 가장 작습니다

| 시나리오 | 출력 tok/s 변화 | TPOT 변화 | ITL/TPOT (on) |
|---|---|---|---|
| S1. 단일 사용자 | **+70.1%** | +47.5% (5.91 → 3.10) | 3.38 |
| S2. 일반 대화 (c=8) | **+6.6%** | +5.7% (9.46 → 8.93) | 2.10 |
| S3. 높은 부하 (c=32) | -13.2% | -15.4% (12.17 → 14.05) | 1.76 |
| S4. 문서 요약 (c=8) | **+18.9%** | -0.7% (9.31 → 9.37) | 1.96 |
| S5. 코드 생성 (c=8) | **+99.7%** | +53.3% (8.31 → 3.88) | 4.15 |

TPOT는 낮을수록 좋으므로 `+`가 빨라진 것입니다.

**5개 중 4개에서 이득입니다.** 다른 5개 모델은 c=8부터 손해로 돌아서는데 Nemotron은
c=8(S2, S4, S5)에서도 이득이고, c=32에서만 -13.2%입니다. 같은 draft 5개인 GLM-5.2가
c=32에서 -76.4%인 것과 대비됩니다.

이유는 `--max-num-seqs 16`(레시피 지정값)으로 보입니다. 다른 모델은 32인데 여기는 16이라
배치가 얕게 유지되고, decode 구간에 GPU 여유가 남아 draft 연산이 경쟁하지 않습니다.
즉 **배치 상한을 낮추면 MTP 손실을 억제할 수 있다**는 사례입니다.

### 장문 생성에서 MTP 이득이 가장 큽니다 (+99.7%)

S5(출력 1,000토큰, c=8)에서 1876.31 tok/s이고 ITL/TPOT가 4.15입니다. draft 5개 중
4개 이상이 채택되는 셈입니다. E2EL도 8550 → 4053ms로 절반이 됩니다.

출력이 길수록 decode 스텝 수가 많아 MTP가 개입할 기회가 늘어납니다. S1(출력 200)에서
3.38인 비율이 S5(출력 1,000)에서 4.15로 올라가는 것이 그 근거입니다.

**측정 결과상 동시 사용자가 적고 출력이 긴 워크로드(코드 생성, 문서 작성)에 MTP가
가장 유리합니다.**

### 단일 요청 throughput이 6개 모델 중 1위입니다

MTP on, S1 기준입니다.

| 모델 | S1 출력 tok/s | TPOT p50 |
|---|---|---|
| **Nemotron-3-Ultra** | **258.40** | **3.10 ms** |
| GLM-5.2-FP8 | 208.25 | 4.69 ms |
| Inkling-NVFP4 | 178.46 | 4.54 ms |
| MiMo-V2.5-Pro-FP8 | 160.30 | 5.57 ms |
| DeepSeek-V4-Pro-FP8 | 113.33 | 8.03 ms |

BF16 체크포인트인데도 1위입니다. active 파라미터가 55B로 가장 큰데 이 결과가 나오는
것은 hybrid Transformer-Mamba 구조 때문으로 보입니다. Mamba(SSM) 레이어는 시퀀스
길이에 선형이라 attention보다 decode가 가볍습니다.

### S3(c=32)에서 TTFT가 높습니다

TTFT p50이 2693ms(off) / 3159ms(on)로 다른 모델의 350~1800ms보다 큽니다.
`--max-num-seqs 16`이 원인입니다. 클라이언트가 32개를 동시에 보내도 서버는 16개만
받으므로 나머지 16개가 대기합니다.

tail latency의 p95/p50은 1.1배(off)로 대기가 비교적 고르게 분포합니다.
**따라서 이 TTFT는 서버 과부하가 아니라 설정된 상한의 결과입니다.** concurrency 32 이상을
받아야 하면 `MAX_NUM_SEQS=32`로 올려 재측정해야 합니다.

### MTP on에서 TPOT와 ITL이 3~4배 갈라집니다

S5에서 TPOT 3.88ms 대 ITL 16.09ms로 4.15배입니다. 이 저장소에서 가장 큰 격차입니다.
한 스텝에서 4개 이상 토큰이 나오므로 스텝 간격(ITL)은 길고 토큰당 시간(TPOT)은
짧습니다.

**체감 속도는 TPOT로 봐야 합니다.** ITL만 보면 MTP off(15.20ms)와 on(16.09ms)이
거의 같아 보여서 이득이 없다고 오판합니다.

## 테스트 시나리오

다른 모델과 동일한 5개 축입니다.

| 시나리오 | 입력 토큰 | 출력 토큰 | concurrency | 요청 수 |
|---|---|---|---|---|
| S1. 단일 사용자 | 200 | 200 | 1 | 30 |
| S2. 일반 대화 부하 | 200 | 200 | 8 | 80 |
| S3. 높은 부하 | 200 | 200 | 32 | 160 |
| S4. 문서 요약형 | 4,000 | 150 | 8 | 40 |
| S5. 코드 생성형 | 300 | 1,000 | 8 | 40 |

`--max-num-seqs 16`(레시피 지정값)이므로 S3의 concurrency 32는 이 상한을 넘습니다.
BF16 가중치 1044 GiB로 KV 예산이 빠듯해 레시피가 낮게 잡은 값입니다.

도구: `vllm bench serve` (`--dataset-name random`, `--backend openai-chat`,
`--ignore-eos`, `--seed 42`). 실행은 `python3 -m runner bench`입니다.

## 재현 방법

```bash
python3 -m runner bench nemotron-3-ultra-bf16 --spec off
```

## 측정하지 않은 것 (한계)

1. **NVFP4 변형**: `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`는
   `vram_minimum_gb: 330`으로 BF16(1320)의 1/4입니다. KV 예산이 크게 늘어
   `--max-num-seqs`를 올릴 수 있으므로 concurrency 시나리오가 달라집니다. 미측정.
2. **`--max-num-seqs` 튜닝**: 16(레시피 지정값) 고정입니다. S3(c=32)이 이 상한을
   넘어 큐 대기가 섞여 있으므로, concurrency throughput은 과소평가된 값입니다.
3. **262144 컨텍스트**: 모델의 네이티브 상한으로 서버를 띄웠지만 벤치마크는
   최대 4,000 토큰 입력까지만 측정했습니다.
4. **Mamba 관련 튜닝**: `--mamba-backend triton`과
   `--mamba-ssm-cache-dtype float32`를 레시피 지정값으로 고정했습니다.
   다른 backend나 dtype의 영향은 모릅니다.
5. **Docker 경로 성능**: 기동과 정답 검증만 했습니다(AWS DLC 0.26.0, KV 3,980,930
   토큰으로 uv와 동일).
6. **KV offload**: 레시피에 `offloading_cpu: verified`와 `offloading_fs: verified`가
   있습니다. 이 모델은 KV 예산이 빠듯하므로 실용적 가치가 있을 수 있으나 미측정.
7. **prefix caching 켠 throughput과 request-rate를 퍼뜨린 측정**: 다른 모델과 같은 한계입니다.

## 참고 링크

- [vLLM Nemotron-3-Ultra recipe](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16)
- [레시피 원본 YAML](https://github.com/vllm-project/recipes/blob/main/models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.yaml)
- [BF16 체크포인트](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16)와 [NVFP4 변형](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4)
- [GLM-5.2](../glm-5.2-fp8/benchmark.md), [V4-Pro](../deepseek-v4-pro-fp8/benchmark.md), [MiMo](../mimo-2.5-pro-fp8/benchmark.md), [Ring](../ring-2.6-1t-fp8/benchmark.md), [Inkling](../inkling-nvfp4/benchmark.md)
