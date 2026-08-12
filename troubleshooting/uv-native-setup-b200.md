# uv native 환경 문제 12가지 (8×B200)

도커 이미지는 시스템 CUDA 툴킷과 빌드 도구를 이미 포함하고 있어 드러나지 않던 문제들이,
uv로 host에 직접 설치할 때 나타날 수 있습니다. 실제 확인한 순서대로 정리했습니다.

12개 모두 [models/glm-5.2-fp8/uv/setup.sh](../models/glm-5.2-fp8/uv/setup.sh)와
[pyproject.toml](../models/glm-5.2-fp8/uv/pyproject.toml)에 반영되어 있어, 새로 설치하면
겪지 않습니다. 아래는 왜 그렇게 되어 있는지에 대한 기록입니다.

## 증상별 색인

error message로 검색해 해당 항목으로 바로 이동하세요.

| 증상 (error message 일부) | 원인 | 해결 | 항목 |
|---|---|---|---|
| `cannot find -lcudart` | pip CUDA 패키지에 `libcudart.so`와 `lib64`가 없음 | 심볼릭 링크 2개 생성 | [1](#1-cannot-find--lcudart) |
| `cannot find -lnvrtc` | 같은 원인, DeepGEMM 소스 빌드가 nvrtc까지 링크 | `libnvrtc.so` 링크 생성 | [2](#2-cannot-find--lnvrtc) |
| `fatal error: Python.h: No such file or directory` | CPython 헤더 패키지 미설치 | `apt-get install python3.12-dev` | [3](#3-fatal-error-pythonh-no-such-file-or-directory) |
| `NVCC compilation failed`, `CUDA compiler and CUDA toolkit headers are incompatible` | nvcc 13.3과 CUDA runtime 13.0 헤더 불일치 | `override-dependencies`로 runtime 13.3.29 고정 | [4](#4-nvcc-compilation-failed-nvcc와-cuda-runtime-헤더-버전-불일치) |
| `No available shared memory broadcast block found in 60 seconds` | FlashInfer 커널을 기동 중에 JIT 컴파일 | `flashinfer-jit-cache` 설치 (버전 일치 필수) | [5](#5-flashinfer-jit-컴파일로-기동이-수십-분) |
| `_find_cuda_home` 에서 `AssertionError` | `deep_gemm`이 import 시점에 nvcc를 찾음 | `serve.sh`에서 `CUDA_HOME` export | [6](#6-deep_gemm-import-시-assertionerror) |
| `ModuleNotFoundError: No module named 'torch'` (DeepGEMM 빌드 중) | venv 미activate로 시스템 python3이 잡힘 | 빌드 전 `source .venv/bin/activate` | [7](#7-deepgemm-빌드가-modulenotfounderror-no-module-named-torch) |
| `Failed to create virtual environment` | 기존 venv가 있으면 `uv venv`가 실패 | `uv venv` 호출 제거, `uv sync`만 사용 | [8](#8-setupsh-재실행-시-failed-to-create-virtual-environment) |
| `error[TYPE_UNSTABLE_JOIN]` (MiMo) | vLLM 0.26.0이 pin하는 `nvidia-cutlass-dsl` 4.6.0의 FA4 SM100 회귀 | 4.7.0으로 override | [9](#9-nvidia-cutlass-dsl-버전을-올려야-합니다-460-회귀) |
| `ModuleNotFoundError: No module named 'scipy'` | Inkling vision tower가 scipy를 쓰지만 vLLM 의존성에 없음 | pyproject에 scipy 추가 | [10](#10-inkling에-scipy가-필요합니다) |
| 오류 없이 기동되지만 벤치마크 수치만 나빠짐 | `uv sync`가 소스 빌드한 `deep_gemm`을 제거 | `preflight.sh`로 기동 전 검사 | [11](#11-uv-sync가-소스-빌드한-deep_gemm을-제거합니다) |
| `The size of tensor a (3072) must match the size of tensor b (6144)` | `ParallelLMHead`에 `prefix` 미전달로 NVFP4 packing이 오적용 | `prefix=maybe_prefix(prefix, "lm_head")` 패치 | [12](#12-k-exaone-nvfp4가-lm_head-shape-불일치로-로드에-실패합니다) |

## 1. `cannot find -lcudart`

```
/usr/bin/ld: cannot find -lcudart: No such file or directory
collect2: error: ld returned 1 exit status
```

pip로 설치되는 CUDA 패키지(`nvidia/cu13`)는 시스템 CUDA 툴킷과 디렉터리 구조가 다릅니다.

```
nvidia/cu13/lib/libcudart.so.13      ← 버전 붙은 이름만 있음
nvidia/cu13/lib64                    ← 없음
```

링커는 `-lcudart`를 받으면 확장자 없는 `libcudart.so`를 찾고, 관례상 `lib64`를 탐색
경로에 넣는 빌드 스크립트도 많습니다. 둘 다 없어서 실패합니다.

```bash
ln -sfn lib "$CU13/lib64"
ln -sfn libcudart.so.13 "$CU13/lib/libcudart.so"
```

## 2. `cannot find -lnvrtc`

1번을 고치면 다음이 나옵니다. 같은 원인이고 대상 라이브러리만 다릅니다.
DeepGEMM 빌드가 `-lnvrtc`로 링크하는데 `libnvrtc.so.13`만 있습니다.

```bash
ln -sfn libnvrtc.so.13 "$CU13/lib/libnvrtc.so"
```

> DeepSeek-V4-Flash 가이드에서는 `-lcudart`만 걸렸습니다. DeepGEMM을 소스 빌드하면
> nvrtc까지 링크해서 하나 더 나옵니다.

## 3. `fatal error: Python.h: No such file or directory`

DeepGEMM의 C++ 확장(`deep_gemm._C`)과 Triton JIT이 호스트 컴파일을 하므로 CPython
헤더가 필요합니다. Ubuntu는 `python3.12`(런타임)와 `python3.12-dev`(헤더)를 분리합니다.

```bash
sudo apt-get install -y python3.12-dev
```

## 4. `NVCC compilation failed`: nvcc와 CUDA runtime 헤더 버전 불일치

서버 기동 중 worker가 종료되며, 상위 stack trace만으로는 원인을 확인하기 어렵습니다.

### 증상

부모 프로세스가 보여주는 스택은 원인이 아닙니다.

```
Exception: WorkerProc initialization failed due to an exception in a background process.
```

워커 로그를 찾아야 실제 원인이 보입니다.

```
RuntimeError: Assertion error (.../jit/compiler.hpp:234): false and "NVCC compilation failed"
.../nvidia/cu13/include/cccl/cuda/std/__cccl/cuda_toolkit.h:41:8: error:
  #error "CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths"
```

### 원인

uv가 해석한 CUDA 서브패키지 버전이 서로 어긋납니다.

| 패키지 | 버전 |
|---|---|
| `nvidia-cuda-nvcc` | 13.3.73 |
| `nvidia-cuda-cccl` | 13.3.3.4.1 |
| **`nvidia-cuda-runtime`** | **13.0.96** ← torch가 요구 |

cccl의 `cuda_toolkit.h`가 두 버전이 **정확히 같기를** 요구합니다.

```c
#if !_CCCL_CUDACC_EQUAL((CUDART_VERSION / 1000), (CUDART_VERSION % 1000) / 10)
#  error "CUDA compiler and CUDA toolkit headers are incompatible, ..."
#endif
```

`CUDART_VERSION`이 13000(13.0)인데 nvcc는 13.3이라 즉시 실패합니다.

### 사전 검증에서 탐지하지 못한 이유

setup 단계에서 nvcc 컴파일을 검증했는데도 통과했습니다. 검증 코드가 이랬기 때문입니다.

```c
#include <cuda_runtime.h>   // 이것만으로는 cccl 체크가 발동하지 않음
```

이 오류는 cccl을 include할 때만 드러납니다. DeepGEMM JIT이 cccl을 쓰므로 기동
중에야 터졌습니다. 그래서 검증 코드에 cccl을 넣었습니다.

```c
#include <cuda_runtime.h>
#include <cuda/std/type_traits>   // 여기서 잡힘
```

### 해결

torch가 13.0.96을 요구하므로 일반 의존성으로는 올릴 수 없습니다. uv의
`override-dependencies`로 강제합니다.

```toml
[tool.uv]
override-dependencies = ["nvidia-cuda-runtime==13.3.29"]
```

`CUDART_VERSION`이 13030이 되어 nvcc 13.3과 맞습니다. CUDA minor version
compatibility로 13.0용 바이너리는 13.3 런타임에서 동작합니다.

> 심볼릭 링크(1, 2번)는 이 단계가 `lib/`를 교체하므로 **반드시 그 다음에** 만들어야 합니다.

## 5. FlashInfer JIT 컴파일로 기동이 수십 분

### 증상

가중치 로딩과 torch.compile이 끝난 뒤 GPU 사용률 0%로 멈춘 것처럼 보입니다.
로그도 조용하고, 엔진은 60초마다 이 메시지만 반복합니다.

```
No available shared memory broadcast block found in 60 seconds. This typically happens
when some processes are hanging or doing some time-consuming work (e.g. compilation, ...)
```

### 진단 방법

작업 중단과 compile 진행 상태를 구분하려면 process 상태를 확인합니다.

```bash
ps -eo comm,etimes,pcpu | awk '$1=="ptxas"||$1=="cicc"'
```

`ptxas`가 CPU 99%로 돌고 있으면 정상 컴파일 중입니다. 부모 `nvcc`는 `do_wait`
상태(CPU 0%)라 부모만 보면 멈춘 것으로 오해합니다.

> 주의: `pgrep -f ptxas`는 문자열 "ptxas"를 포함한 **자기 자신의 명령줄**도 잡습니다.
> 위처럼 `comm`(실행 파일 이름)으로 매칭해야 정확합니다.

컴파일 대상도 확인할 수 있습니다.

```bash
readlink /proc/<ptxas_pid>/cwd
# → ~/.cache/flashinfer/0.6.14/100a/cached_ops/fused_moe_trtllm_sm100
```

### 원인

`flashinfer-python`만 설치하면 커널 바이너리가 없어 기동 중에 하나씩 컴파일합니다.
관측된 커널 하나당 최대 약 5분이고, 커널이 여러 개라 총 수십 분이 걸립니다.

### 해결

사전 컴파일 커널 패키지를 설치합니다. PyPI에는 없습니다(`pip install
flashinfer-jit-cache`는 404). FlashInfer 전용 인덱스에만 있습니다.

```toml
[project]
dependencies = ["flashinfer-jit-cache==0.6.14"]

[[tool.uv.index]]
name = "flashinfer"
url = "https://flashinfer.ai/whl/cu130"
explicit = true

[tool.uv.sources]
flashinfer-jit-cache = { index = "flashinfer" }
```

956개 커널(2.0 GB)이 설치되고 JIT 컴파일이 사라집니다.

### 버전이 반드시 일치해야 합니다

`flashinfer-python`과 `flashinfer-jit-cache`의 버전이 다르면 kernel을 찾지 못하고
**오류 없이 JIT 경로로 fallback합니다**. 이 경우 기동에 다시 수십 분이 걸릴 수 있습니다.
setup.sh가 두 package의 버전을 검사합니다.

```bash
fi_py=$(... version("flashinfer-python"))
fi_jit=$(... version("flashinfer-jit-cache").split("+")[0])
[ "$fi_py" = "$fi_jit" ] || exit 1
```

참고로 `flashinfer-cubin`은 PyPI에 0.6.13까지만 있어서 0.6.14와 맞지 않습니다
(AWS DLC 이미지는 두 패키지를 모두 0.6.14로 넣습니다).

### Index URL 확인 근거

AWS DLC 이미지의 빌드 히스토리에서 확인했습니다. pull 없이 조회할 수 있습니다.

```bash
TOKEN=$(curl -s https://public.ecr.aws/token/ | jq -r .token)
# manifest → config blob → .history 의 created_by 를 grep
```

거기에 이 줄이 있었습니다.

```
uv pip install --system flashinfer-jit-cache==${FLASHINFER_VERSION} \
  --index-url https://flashinfer.ai/whl/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.')
```

## 6. `deep_gemm` import 시 `AssertionError`

설치는 성공했는데 import가 실패합니다.

```
File ".../deep_gemm/__init__.py", line 117, in _find_cuda_home
    assert cuda_home is not None
AssertionError
```

`deep_gemm`이 **import 시점에** nvcc를 찾습니다. 빌드 때만 필요한 게 아니라 런타임에도
`CUDA_HOME`이 필요합니다. `serve.sh`가 export합니다.

```bash
export CUDA_HOME="$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
```

## 7. DeepGEMM 빌드가 `ModuleNotFoundError: No module named 'torch'`

setup.sh를 처음부터 다시 돌려 재현성을 검증하다가 찾은 문제입니다.

```
🏗️  Building DeepGEMM wheel...
Traceback (most recent call last):
  File "/tmp/.../deepgemm/setup.py", line 8, in <module>
    import torch
ModuleNotFoundError: No module named 'torch'
```

vLLM의 `tools/install_deepgemm.sh`는 `python3 setup.py bdist_wheel`을 호출합니다.
venv를 activate하지 않으면 시스템 python3이 잡혀서 venv에 설치된 torch를 못 봅니다
(DeepGEMM의 `setup.py`가 torch를 import 합니다). 수동으로 activate한 뒤에는 성공하므로,
수동 실행에서는 venv가 이미 활성화돼 있어 setup script에서 누락하기 쉬운 조건입니다.

```bash
source "$VENV/bin/activate"
bash "$tmpdir/install_deepgemm.sh"
```

## 8. setup.sh 재실행 시 `Failed to create virtual environment`

같은 검증에서 나온 두 번째 문제입니다.

```
error: Failed to create virtual environment
  Caused by: A virtual environment already exists at: .venv
```

`uv venv`는 기존 venv가 있으면 `--clear` 없이는 실패합니다. 그런데 `uv sync`가 venv를
알아서 만들고 있으면 재사용하므로, `uv venv` 호출 자체가 불필요했습니다. 제거하면
setup.sh를 몇 번 실행해도 안전합니다.

```bash
uv sync --group build --python 3.12   # uv venv 호출 없음
```

## 9. `nvidia-cutlass-dsl` 버전을 올려야 합니다 (4.6.0 회귀)

vLLM 0.26.0이 pin하는 4.6.0에는 FA4 SM100 kernel 버그가 있어 MiMo 서버 기동이 실패합니다.

### 4.6.0에서 MiMo 서버 기동이 실패합니다

가중치 로딩과 torch.compile을 마친 뒤 CuTeDSL warmup에서 worker process 8개가
모두 종료됩니다.

```
RuntimeError: Worker failed with error '
error[TYPE_UNSTABLE_JOIN]: `n_block_first` has type `None` on one path and `Int32` on another.
    --> vllm/vllm_flash_attn/cute/flash_fwd_sm100.py:1484
```

vLLM의 알려진 버그입니다([vllm#51286](https://github.com/vllm-project/vllm/issues/51286)):
FA4 SM100 커널의 `is_split_kv=True` 경로에서 `n_block_first`가 `scf.if` 영역 안에서
처음 정의되어 타입이 갈립니다. 이슈의 실측 표는 4.6.0과 4.6.1 실패, 4.6.2와 4.7.0
정상으로 기록되어 있습니다.

### 해결

```toml
[tool.uv]
override-dependencies = [
    "nvidia-cutlass-dsl==4.7.0",
    "nvidia-cutlass-dsl-libs-cu13==4.7.0",
    "nvidia-cutlass-dsl-libs-base==4.7.0",
    "nvidia-cutlass-dsl-libs-core==4.7.0",
]
```

8개 모델 모두 4.7.0에서 기동과 정답 검증을 통과했습니다. MiMo, Ring, Nemotron,
Inkling은 4.7.0에서 benchmark도 완료했습니다.

### 참고: `cutlass.CUDA_VERSION` 오보고 가능성

4.7.0으로 올리는 과정에서 Inkling server가 아래 오류로 종료된 사례가 있습니다.

```
TypeError: fmax() takes 2 positional arguments but 3 positional arguments
           (and 3 keyword-only arguments) were given
  → vllm/third_party/tml_fa4/utils.py:355
```

vLLM의 Inkling FA4 코드가 `cutlass.CUDA_VERSION`으로 분기하기 때문입니다.

```python
from cutlass import CUDA_VERSION
if CUDA_VERSION.major == 12 and CUDA_VERSION.minor == 9:
    # 구 API: 결과 타입을 첫 인자로 넘김
    return Float32(nvvm.fmax(T.f32(), ...))
```

CUDA 13 환경에서 12.9로 보고되면 구 API 분기를 타고 신 API에 인자 3개를 전달해
오류가 발생합니다.

**다만 현재 환경에서는 재현되지 않습니다.** Inkling을 4.7.0으로 기동한 최근 로그에
이 오류가 발생하지 않았고 benchmark도 완료됐습니다. 당시와 지금 사이에 다른 package version이
바뀌었을 가능성이 있는데, 그 시점 로그가 남아 있지 않아 원인을 특정하지 못했습니다.

버전을 확인하는 방법입니다.

```bash
CUDA_HOME=.../nvidia/cu13 .venv/bin/python -c "
from cutlass import CUDA_VERSION; print(CUDA_VERSION)"
# DSLCudaVersion(major=13, minor=3)  ← 13.3이어야 정상
```

기동 중 `fmax()` 오류를 만나면 이 값을 먼저 확인하세요. 12.9로 나오면
`nvidia-cutlass-dsl==4.6.2`로 내리는 것이 우회책입니다.

## 10. Inkling에 `scipy`가 필요합니다

```
File ".../vllm/models/inkling/common/towers.py", line 100, in plan_out_scales
    from scipy.optimize import linear_sum_assignment
ModuleNotFoundError: No module named 'scipy'
```

Inkling은 네이티브 멀티모달이라 텍스트만 서빙해도 vision tower가 초기화되고,
그 안에서 `scipy.optimize.linear_sum_assignment`를 씁니다. vLLM 자체 의존성에는
없고, 이미지별로 다릅니다.

| 환경 | scipy |
|---|---|
| uv (vllm 0.26.0) | ❌ 없음 → pyproject에 추가 |
| AWS DLC 0.26.0 | ✅ 1.18.0 |
| `vllm/vllm-openai:nightly` | ❌ 없음 |

## 11. `uv sync`가 소스 빌드한 `deep_gemm`을 제거합니다

`deep_gemm`은 PyPI에 wheel이 없어 소스 빌드로 설치하므로 `pyproject.toml`에
선언할 수 없습니다. 그래서 나중에 `uv sync`를 다시 돌리면(예: 의존성 하나 추가)
uv가 "선언되지 않은 package"로 판단해 오류 없이 제거합니다.

그 상태에서도 서버는 기동하지만 FP8 경로가 느린 kernel로 fallback해 benchmark
성능만 낮아집니다. 명시적인 오류가 없어 preflight 검사가 필요합니다.

`scripts/preflight.sh`가 기동 전에 잡습니다.

```bash
VENV_PY=".../.venv/bin/python" NEEDS_DEEPGEMM=1 bash scripts/preflight.sh
```

주의: `deep_gemm`은 import 시점에 nvcc를 찾으므로 `CUDA_HOME` 없이 검사하면
정상 환경도 실패로 판정합니다(처음에 그렇게 만들어서 오진했습니다). preflight가
`CUDA_HOME`을 넣어 검사합니다.

## 12. K-EXAONE NVFP4가 `lm_head` shape 불일치로 로드에 실패합니다

NVFP4 변형에서만 발생합니다. FP8은 정상입니다.

```
RuntimeError: The size of tensor a (3072) must match the size of tensor b (6144)
  at non-singleton dimension 1
```

스택 트레이스가 `vocab_parallel_embedding.py`의 `weight_loader`를 가리키지만,
어느 파라미터인지는 나오지 않습니다. `AutoWeightsLoader._load_param`을 감싸서
확인했습니다.

```
FAILED param prefix='lm_head.weight' param.shape=(19200, 3072)
```

- 19200 = 153600 / 8 → TP8 분할은 정상
- 3072 = 6144 / 2 → **NVFP4 packing factor 2가 lm_head에 잘못 적용**

체크포인트의 `lm_head.weight`는 BF16 (153600, 6144)이고 `hf_quant_config.json`의
`exclude_modules`에 `lm_head`가 들어 있습니다. 양자화 대상이 아닌데도 양자화된
크기로 파라미터가 만들어집니다.

### 원인: `ParallelLMHead`에 `prefix`가 전달되지 않습니다

`exaone_moe.py`가 `lm_head`를 만들 때 `prefix` 인자를 빠뜨렸습니다.

```python
self.lm_head = ParallelLMHead(
    self.unpadded_vocab_size,
    config.hidden_size,
    org_num_embeddings=config.vocab_size,
    padding_size=...,
    quant_config=quant_config,
    # prefix가 없습니다
)
```

`prefix`가 기본값 `""`이면 ModelOpt의 `is_layer_excluded("")`가 `False`를 반환하고,
`exclude_modules`에 `lm_head`가 있어도 반영되지 않습니다. 판정 자체는 정상입니다.

```python
>>> qc.is_layer_excluded('lm_head')
True
>>> qc.is_layer_excluded('')      # prefix 미전달 시 이 값이 쓰입니다
False
```

vLLM 0.26.1rc1.dev523 기준으로 `ParallelLMHead`를 쓰는 모델 133개 중 127개는
`prefix=maybe_prefix(prefix, "lm_head")`를 넘기고 `exaone_moe.py`가 예외입니다.
FP8 변형은 `lm_head`를 양자화하지 않으므로 이 버그가 드러나지 않습니다.

### 해결

한 줄을 추가합니다. `maybe_prefix`는 이미 import되어 있고 바로 위에서 쓰입니다.

```python
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
```

`uv sync`를 다시 돌리면 사라지므로 스크립트로 만들어 두었습니다.

```bash
bash scripts/patch-exaone-lm-head.sh models/k-exaone-2.0-nvfp4/uv
```

`python3 -m runner preflight k-exaone-2.0-nvfp4`가 패치 누락을 검사합니다.

## Docker(AWS DLC)와의 비교

`public.ecr.aws/deep-learning-containers/vllm:0.26.0-gpu-py312-soci` 이미지를 조사한 결과입니다.

| 문제 | uv | AWS DLC 0.26.0 |
|---|---|---|
| 1, 2. `lib64` / `libcudart.so` | 필요 | 해결됨 (정상 레이아웃) |
| 2. `libnvrtc.so` | 필요 | **여전히 없음** (DeepGEMM 빌드 시에만 문제) |
| 3. `Python.h` | 필요 | 해결됨 (포함) |
| 4. nvcc vs runtime 버전 | 필요 | 해결됨 (nvcc 13.0.88 + CUDART 13000으로 일관) |
| 5. FlashInfer JIT | 필요 | 해결됨 (`flashinfer-jit-cache` + `flashinfer-cubin` 둘 다 0.6.14) |
| 6. `CUDA_HOME` | 필요 | 미설정 (DeepGEMM 쓸 때만 문제) |
| DeepGEMM | 소스 빌드 (약 2분) | **미설치** |

이미지 내용은 pull 없이 확인할 수 있습니다.

```bash
docker run --rm --entrypoint python3 <IMAGE> -c "
import importlib.metadata as m
for p in ['vllm','flashinfer-python','flashinfer-jit-cache','deep-gemm']:
    try: print(p, m.version(p))
    except Exception: print(p, 'absent')"
```
