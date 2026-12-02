# A.X K2를 vLLM 0.26.0에서 돌리기 (이식 기록)

8월에는 SKT가 vLLM 0.23.0용으로 공개한 A.X-K2 구현을 0.26.0에 옮겼습니다. 12월에는 0.34.0 컨테이너에서 희소 어텐션과 긴 입력 검색을 확인했습니다. [12월 설정과 결과](../models/ax-k2-fp8/README_ko.md)

8월 환경에서 패치를 적용하는 명령입니다.

```bash
bash scripts/patch-axk2-support.sh models/ax-k2-fp8/uv
```

## 8월에 바꾼 항목

| 항목 | 값 |
|---|---|
| 옮긴 것 | 신규 파일 2개(2706줄) + 기존 파일 등록 6줄 |
| 기존 코드 수정 | 없음 (삭제 0줄) |
| 0.26.0에 없는 심볼 | **0개** (axk2.py가 import하는 30개 모듈 전수 검사) |
| 검증 | 기동 6분 20초, 정답/thinking/tool calling 통과, sparse 경로 활성 확인 |
| nightly(0.26.1) | 지원하지 않습니다. `FusedMoE` 위치가 바뀌어 import에 실패합니다 |

## 왜 upstream으로는 안 되는가

upstream에는 `AXK1ForCausalLM`만 등록되어 있고 `AXK2ForCausalLM`이 없습니다
(2026-08-10 main 기준, 관련 PR/이슈도 0건). 로딩은 아키텍처 미지원으로 바로 실패합니다.

AXK1에 매핑할 수도 없습니다. A.X K2의 attention 구조가 AXK1과 다릅니다.

| A.X K2 config 필드 | 값 | upstream AXK1 구현 |
|---|---|---|
| `index_topk` | 2048 | 없음 |
| `index_n_heads`, `index_head_dim` | 64, 128 | 없음 |
| `attention_output_gate`, `attn_gate_fused` | true, true | 없음 |
| `gated_norm`, `gated_norm_rank` | true, 16 | 없음 |

`AXK1MLAAttention`은 `indexer=None, is_sparse=False`로 **하드코딩**되어 있습니다.
즉 sparse attention 경로 자체가 없습니다. 강제로 태우면 게이트와 indexer 텐서가
무시되어 **오류 없이 출력이 틀립니다.** 이 실패 방식이 더 위험합니다.

## 무엇을 옮겼는가

포크의 고유 커밋은 5개인데 A.X K2 관련은 2개입니다(나머지 3개는 DSpark 추측
디코딩과 Dependabot 설정으로 무관).

| 커밋 | 내용 | 변경 |
|---|---|---|
| `ab93b327` | `[Model] Add SKT A.X K2 (axk2)` | 6 files, +2694, **-0** |
| `57c7f325` | 비-fused attention gate 체크포인트를 명시적으로 거부 | +18 |

### 신규 파일 2개

**`vllm/model_executor/models/axk2.py`** (2570줄) 모델 구현입니다. 핵심 클래스는
이렇게 나뉩니다.

| 클래스 | 역할 |
|---|---|
| `Indexer` | SGA의 top-k 토큰 선택. `SparseAttnIndexer`를 감쌉니다 |
| `AXK2GatedRMSNorm`, `AXK2GatedRMSNorm2` | Gated Norm (RMSNorm 뒤 입력 의존 게이트) |
| `AXK2MLAAttention` | MLA에 출력 게이트와 sparse 경로를 연결 |
| `AXK2GatedMultiHeadLatentAttentionWrapper` | fused gate 언팩과 `sigmoid` 적용 |
| `AXK2MoE` | 256 routed + 1 shared expert |
| `AXK2ForCausalLM` | 진입점 |

**`vllm/transformers_utils/configs/axk2.py`** (136줄) `AXK2Config`입니다.
`model_type = "axk2"`.

### 기존 파일 수정 6줄

모두 class나 model type을 등록하는 한 줄 변경이며 기존 실행 로직은 수정하지 않습니다.

| 파일 | 추가한 것 | 빠뜨리면 |
|---|---|---|
| `models/registry.py` | `"AXK2ForCausalLM": ("axk2", "AXK2ForCausalLM"),` | 아키텍처 미지원으로 로딩 실패 |
| `transformers_utils/config.py` | `axk2="AXK2Config",` | config 클래스를 못 찾음 |
| `configs/__init__.py` | 클래스→모듈 매핑, `__all__` (2줄) | `AXK2Config` import 실패 |
| `model_arch_config_convertor.py` | MLA 판정 목록 2곳에 `"axk2"` | **오류 없이 일반 attention으로 fallback** |

`is_deepseek_mla()`가 `False`이면 일반 어텐션용 KV 캐시를 할당합니다. MLA 경로에서는 `head_size`가 576입니다(512 + 64).

## 0.26.0에서 되는 이유

`axk2.py`가 import하는 vLLM 내부 모듈 30개를 AST로 뽑아 전수 검사했습니다.

| 대상 | 없는 심볼 |
|---|---|
| **0.26.0** | **0건** |
| 0.26.1rc1.dev (nightly) | 1건 (`fused_moe.FusedMoE`) |

SKT fork는 v0.23.0 기반이지만, A.X K2가 사용하는 하위 module의 interface가
0.26.0과 호환됩니다.

```python
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.v1.attention.backends.mla.indexer import ...
from vllm.v1.kv_cache_interface import MLAAttentionSpec
```

DeepSeek-V3.2 지원과 함께 추가된 sparse attention 기능이며, A.X K2가 이를 재사용합니다.
별도로 추가하는 부분은 model code입니다.

반대로 nightly는 안 됩니다. `FusedMoE`가 `layers.fused_moe`에서 옮겨졌습니다.
그래서 패치 스크립트는 0.26.0이 아니면 거부합니다(`FORCE=1`로 우회 가능하되 권장하지 않음).

## 이식 과정에서 확인한 문제

**`model_type` 대소문자가 버전마다 다릅니다.** v0.23.0 기반 fork는 A.X K1을
`"AXK1"`로, 0.26.0은 `"axk1"`로 씁니다. 클래스 이름(`AXK1ForCausalLM`,
`AXK1Config`)은 양쪽 다 대문자입니다.

`"AXK1"`을 기준으로 삽입 위치를 찾으면 0.26.0에서는 일치하지 않아 MLA 판정 등록만
오류 없이 누락됩니다. 그 상태에서도 모델은 기동합니다. patch script는 두 표기를 정규식으로
처리하며, anchor를 찾지 못하면 실패로 종료합니다.

**같은 스크립트를 다시 돌렸을 때 "이미 패치됨"이 잘못 나왔습니다.** 처음에는 `axk2.py`가
있고 registry에 이름이 있으면 끝난 것으로 판정했는데, 위 함정 때문에 일부만 적용된
상태가 완료로 통과했습니다. 지금은 파일을 뒤지지 않고 vLLM에 직접 물어봅니다.

```python
assert "AXK2ForCausalLM" in ModelRegistry.get_supported_archs()
from vllm.transformers_utils.configs import AXK2Config
assert '"axk2"' in open(convertor.__file__).read()   # MLA 판정
importlib.import_module("vllm.model_executor.models.axk2")
```

**`uv sync`가 이식분을 지웁니다.** site-packages를 직접 고치는 방식이라 vllm이
재설치되면 사라집니다. 그러면 다음 기동이 아키텍처 미지원으로 실패합니다.
`scripts/preflight.sh`가 `NEEDS_AXK2=1`일 때 이것을 검사하고, `serve.sh`가 기동
직전에 호출합니다. `deep_gemm`이 같은 이유로 사라지는 문제와 구조가 같습니다.

## 이식이 제대로 됐는지 확인하는 방법

이름 등록 외에도 실제 실행 경로가 동작하는지 네 가지 항목으로 확인했습니다.

**1. config가 읽히고 MLA로 판정되는가**

```
config 로드: AXK2Config | model_type: axk2
  layers 61 | experts 256 | kv_lora_rank 512 | index_topk 2048
  attn_gate_fused: True | gated_norm: True
is_deepseek_mla: True
head_size     : 576      ← kv_lora_rank 512 + qk_rope 64, MLA 경로
quantization  : fp8
```

**2. sparse 백엔드가 실제로 선택되는가** 서버 로그에서 확인합니다.

```
Using FLASHINFER_MLA_SPARSE attention backend
Using FLASH_ATTN MLA prefill backend
Using DEEPGEMM Fp8 MoE backend
DSA indexer decode path: use_flattening=False (next_n=1, indexer_cache=False)
```

`FLASHINFER_MLA_SPARSE`와 `DSA indexer`가 나오면 SGA가 살아 있습니다. 로드하는
커널 이름에도 드러납니다: `fmhaSm100fKernel_...HQk576HV512PagedKvDenseStaticTokenSparse...`
(`HQk576HV512`가 MLA latent 차원, `TokenSparse`가 sparse 경로).

**3. 출력이 맞는가** `python3 -m runner verify ax-k2-fp8`으로 정답, thinking 모드
분리, tool calling 3가지를 확인합니다. gate나 indexer tensor가 무시되면 이 단계에서
검증에 실패합니다.

**4. 반복 측정** 같은 구성에서 두 번 실행했을 때 시나리오별 TPOT 차이는 0.2~0.7%였습니다.

## 첫 기동에는 kernel 준비 시간이 포함됩니다

6분 20초 걸렸고 대부분 커널 작업입니다. 모델 카드도 "first launch is dominated by
one-time kernel work"라고 안내합니다. sparse MLA 커널 일부는 `flashinfer-jit-cache`에
없어서 런타임에 NVIDIA 서버에서 cubin을 받아옵니다.

```
flashinfer.jit: Fetching .../fmhaSm100fKernel_...TokenSparse....cubin
  -> ~/.cache/flashinfer/cubins/...
```

벤치마크에서는 첫 회차 S2와 S4의 TTFT tail latency로 나타났습니다. warmup 구간에
다운로드하고 cache하므로 2회차에서는 사라졌습니다(S2 배율 19.3x → 1.2x).
`VLLM_CACHE_ROOT`와 `~/.cache/flashinfer`는 영구 저장소에 두고 첫 측정은 결과에서
제외하는 편이 좋습니다.

## Upstream에 병합된 이후

카드에 "Upstreaming is in preparation"이라고 적혀 있습니다. 병합되면 이 이식은
불필요해집니다. `AXK2ForCausalLM`이 등록된 버전이면 패치 스크립트는 "이미
패치되어 있습니다"로 종료되므로 patch script를 유지해도 문제가 없습니다.

## 참고

- [skt/A.X-K2](https://huggingface.co/skt/A.X-K2) (모델 카드)
- [SKT-AI/vllm](https://github.com/SKT-AI/vllm) 브랜치 `axk2-v0.23.0` (이식 원본)
- [SKT-AI/A.X-K2](https://github.com/SKT-AI/A.X-K2) (운영 상세, 커널 사전 점검)
- 측정 결과는 [models/ax-k2-fp8/benchmark.md](../models/ax-k2-fp8/benchmark.md)
- 환경 구성 문제는 [uv-native-setup-b200.md](uv-native-setup-b200.md), 측정 신뢰성은 [benchmark-integrity.md](benchmark-integrity.md)
