# 벤치마크 수치를 신뢰할 수 있게 만들기

여러 모델과 spec on/off, uv/Docker 조합을 자동 측정하면 실행은 성공했지만 결과가 잘못된
경우가 생길 수 있습니다. 실제로 확인한 사례 10건과 이를 방지하는 검사를 정리했습니다.

## 측정 전후 확인할 항목

- **시작 전** 포트에 이전 서버가 남아 있는지, GPU 메모리가 해제됐는지 확인합니다. 실행마다 결과 디렉터리와 로그 파일을 구분합니다.
- **완료 후** JSON의 `runner_meta`에서 모델, vLLM 버전, 엔진 인자와 측정 시각을 확인합니다.
- **지연이 큰 경우** `python3 -m runner summary <dir>`로 요청별 첫 토큰 지연을 보고 같은 조건에서 한 번 더 실행합니다. 8월 K-EXAONE S5의 반복 측정 5회는 577.60~579.72 tok/s였습니다.
- **추측 디코딩**은 서버가 제안한 토큰 수와 채택한 토큰 수로 확인합니다. [12월 DSpark 결과](../reports/2026-12-02-b200.md#dspark-토큰-채택률)

## 사례 1: 기동 실패 후 이전 서버에 붙어 측정 (포트 8000 잔존)

다른 서버의 결과를 현재 실행 결과로 저장할 수 있는 문제입니다.

Inkling MTP를 draft 8로 띄우려 했는데 vLLM이 거부했습니다.

```
pydantic ValidationError: Inkling MTP currently supports exactly one speculative token
```

그런데 검증이 PASS했고 5개 benchmark 시나리오도 모두 실행됐습니다. 포트 8000에
이전 spec-off 서버가 남아 있어서, `curl /v1/models`가 200을 반환했기 때문입니다.

결과적으로 `bench-results-spec`(MTP on) 디렉터리에 MTP off 서버의 수치가
저장됐습니다. 파일 타임스탬프를 보고서야 알아챘습니다.

```
== bench-results (spec off)
   s1-single.json  00:05  out  113.67   ← 이 시각에 덮어써짐
== bench-results-spec (spec on)
   s1-single.json  00:12  out  153.58
   s5-codegen.json 00:07  out  472.87   ← 이전 실행의 잔여물
```

### 방지 방법 3가지

**(1) 기동 전에 포트가 비어 있는지 확인합니다** (`runner/server.py`)

```python
if served_model(port) is not None:
    raise StartupError(f"기동 전에 이미 포트 {port}에 서버가 응답합니다")
```

**(2) 설정 오류를 즉시 감지합니다** (`runner/server.py`)

설정 오류는 시간이 지나도 해결되지 않으므로 유예 구간에서도 바로 실패시킵니다.

```python
_CONFIG_ERROR = re.compile(
    r"ValidationError|ValueError: |ArgumentError|unrecognized arguments|error: argument"
)
if _CONFIG_ERROR.search(text):
    proc.kill()
    raise StartupError(f"설정 오류로 기동 실패: {hint}")
```

**(3) 측정 직전에 서빙 중인 모델 이름을 확인합니다** (`runner/bench.py`)

```python
if handle.served_name != model.served_name:
    raise BenchError(
        f"서버가 다른 모델을 서빙 중입니다: {handle.served_name} "
        f"(기대: {model.served_name})"
    )
```

## 사례 2: 이전 실행의 결과 파일이 섞임 (stale JSON)

출력 폴더에 이전 결과가 남아 있으면 실패한 시나리오 자리에 지난 실행의 수치가 표시됩니다.

`runner/bench.py`가 측정 전에 결과 디렉터리를 비웁니다.

```python
stale = list(out_dir.glob("*.json")) + list(out_dir.glob("*.log"))
if stale:
    _log.info("이전 결과 %d개를 삭제합니다: %s", len(stale), out_dir)
    for f in stale:
        f.unlink()
```

## 사례 3: GPU 메모리가 비기 전에 다음 서버를 띄움

`sleep 8` 같은 고정 대기로는 부족합니다. 1 TiB급 모델은 process가 종료된 뒤에도
GPU 메모리 반환에 시간이 걸리고, 그 사이에 새 서버를 띄우면 EngineCore가
`startup_handshake` 단계에서 5분 timeout으로 종료됩니다(Nemotron에서 확인했습니다).

```
RuntimeError: Did not receive response from front-end process within 5 minutes
```

프로세스가 사라지고 GPU 메모리가 실제로 비는 것을 확인합니다(`runner/gpu.py`).

```python
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    if server_count() == 0 and memory_used_mib() < 2000:
        return True
    time.sleep(5)
```

## 사례 4: 프로세스 수를 잘못 집계함 (검사 프로세스 포함)

서버를 모두 종료한 상태에서 명령 세 개를 실행했습니다. 명령줄 전체를 검색한 두 경우에는 검색 프로세스까지 집계됐습니다.

| 방법 | 결과 |
|---|---|
| `ps -eo cmd \| grep -c 'VLLM::'` | 4 (grep 자신 포함) |
| `pgrep -c -f 'VLLM::.*'` | 2 |
| **`ps -eo comm \| grep -c '^VLLM'`** | **0 (정확)** |

vLLM 워커는 프로세스 이름을 `VLLM::Worker_TP0` 형태로 바꿔 달기 때문에
`comm`(실행 파일 이름) 기준이 통합니다.

## 사례 5: 기동 초기 상태를 종료로 오판 (worker fork 지연)

한 실행에서는 시작 후 30초에도 워커가 보이지 않아 정상 로딩 중인 서버를 실패로 기록했습니다.

두 가지를 넣었습니다.

- **유예 구간**: 첫 `GRACE_SECONDS`(기본 180초)에는 종료 여부를 판정하지 않습니다.
- **로그 성장 검사**: 로그 파일이 자라고 있으면 살아있는 것으로 봅니다. 진행 중인
  서버는 로딩 진행률을 계속 출력하므로 프로세스 유무보다 신뢰할 수 있습니다.

## 사례 6: `set -e` 환경에서 진단 메시지가 소실

오케스트레이션을 `runner` 패키지로 옮긴 이유 중 하나입니다. 셸 스크립트 시절
`set -euo pipefail` 환경에서는 아래 코드가 메시지를 출력하기 전에 script를 종료했습니다.

```bash
# ls가 파일을 못 찾으면 종료 코드 2 → pipefail로 스크립트 종료
old_count="$(ls "$OUT_DIR"/*.json 2>/dev/null | wc -l)"

# curl 실패가 곧바로 스크립트를 죽여서 아래 echo에 도달하지 못함
served="$(curl ... | python3 -c '...' 2>/dev/null || echo "")"
```

스크립트는 메시지 없이 종료 코드 2를 반환했습니다. Python 버전은 실패한 명령과 오류 메시지를 로그에 남깁니다.

```python
def _get_json(url: str, timeout: int = 5) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except _NET_ERRORS:
        return None
```

`serve.sh`와 `setup-uv-env.sh`는 셸로 남겼습니다(플래그 선택 근거 주석이 핵심이라
옮기면서 잃을 위험이 큽니다). 그쪽을 수정할 때는 위 함정이 여전히 적용됩니다.

## 사례 7: 다운로드 미완을 완료로 판정 (index.json 지연)

`index.json`이 아직 안 받아진 상태를 "index 없음 = 단일 샤드 모델"로 처리했더니,
Ring을 139/175 샤드에서 완료로 판정하고 기동을 시도했습니다.

`hf download`는 파일 순서를 보장하지 않으므로 index가 늦게 올 수 있습니다.
index가 없으면 미완료로 보고, 실제 single-shard 모델만 예외로 통과시킵니다.

```python
if not os.path.exists(idx):
    shards = [f for f in files if f.endswith('.safetensors')]
    single = shards == ['model.safetensors']
    sys.exit(0 if single else 1)
```

## 사례 8: venv 생성 후 폴더 이름 변경으로 경로가 깨짐

모델 폴더에 정밀도를 붙이려고 `models/glm-5.2` → `models/glm-5.2-fp8`으로 rename한
직후 기동이 실패했습니다.

```
serve.sh: line 69: exec: vllm: not found
```

venv는 절대 경로를 내부에 저장합니다. `bin/activate`, 모든 console script의
shebang, `pyvenv.cfg`가 생성 당시 경로를 담고 있어서 폴더를 옮기면 전부 어긋납니다.

```
$ head -1 .venv/bin/vllm
#!/home/ubuntu/.../models/glm-5.2/uv/.venv/bin/python   ← 구 경로
```

preflight가 이 문제를 탐지하지 못했습니다. preflight는 python을
절대 경로로 직접 호출하므로 shebang을 타지 않고, `deep_gemm`과 FlashInfer 검사가
모두 정상 통과합니다. 그런데 `serve.sh`의 `source .venv/bin/activate`는 PATH를
이전 경로로 설정하므로 `vllm`을 찾지 못합니다. 이름을 바꾼 5개 모델의 venv가 모두 이
상태였고, 재측정 첫 시도에서 GLM 실행이 누락됐습니다.

### 복구

venv 내부의 이전 경로를 현재 경로로 교체하면 재설치 없이 복구할 수 있습니다.

```python
for f in list(venv.glob('bin/*')) + [venv / 'pyvenv.cfg']:
    if f.is_file() and not f.is_symlink():
        data = f.read_bytes()
        if old_path.encode() in data:
            f.write_bytes(data.replace(old_path.encode(), new_path.encode()))
```

모델당 59개 파일이 수정됐습니다.

### 재발 방지

`runner/preflight.py`가 venv 내부 경로와 현재 위치를 비교합니다.

```python
activate = python.parent / "activate"
if activate.is_file() and str(python.parent.parent) not in activate.read_text():
    problems.append("venv 내부 경로가 현재 위치와 다릅니다 ...")
```

## 사례 9: TTFT tail이 벌어지는 두 원인 (chunked prefill과 추측 디코딩)

요청별 첫 토큰 지연은 `--save-detailed`로 확인합니다.

### 긴 입력을 나눠 처리한 경우

GLM의 S4(입력 4,000토큰)에서는 같은 단계에 처리한 요청들이 첫 토큰을 비슷한 시각에 받았습니다. 단위는 ms입니다.

```
   0- 7:    598    277    598   1215    907    907   1215   1366
   8-15:    242   2794   2794   3088   3088   5429   5428   5716
  16-23:    251    548    548    837    837    935    935   1086
```

아래는 첫 토큰 지연의 p95를 중앙값으로 나눈 값입니다.

| 시나리오 | 입력 | GLM-5.2 | K-EXAONE | MiMo |
|---|---|---|---|---|
| S1, S2, S3, S5 | 200-300 | 1.0-1.2배 | 1.0-1.2배 | 1.1-1.4배 |
| **S4** | **4,000** | **5.9배** | **1.6배** | **8.4배** |

긴 입력 시나리오는 임계값을 따로 둬야 합니다. `runner/results.py`가 S4에만
10배 임계값을 적용합니다(다른 시나리오는 5배).

### 동시 요청 32개에서 MTP를 켠 경우

8월 GLM의 S3에서 첫 요청 32개의 첫 토큰 지연 중앙값은 7,997 ms였고, 다음 32개는 730 ms였습니다. MTP를 켜면 전체 요청의 첫 토큰 지연 p95는 456 ms에서 8,250 ms로, 토큰당 시간의 중앙값은 16.43 ms에서 39.41 ms로 늘었습니다.

`runner`는 가장 긴 첫 토큰 지연이 전체 측정 시간의 25% 이상인지 확인해 경고를 표시합니다.

## 사례 10: 같은 설정인데 throughput이 재현되지 않음 [미해결]

같은 설정에서 처리량이 달라진 사례입니다. 원인은 확인하지 못했습니다.

### 증상

각 모델의 첫 측정 세트에서 TTFT p95가 p50의 수십 배로 튑니다.

| 모델 | 시나리오 | p50 | p95 | 배수 |
|---|---|---|---|---|
| GLM-5.2 | s5-codegen | 128.0 | 21040.7 | 164배 |
| DeepSeek-V4-Pro | s2-chat | 342.1 | 38622.9 | 113배 |
| K-EXAONE FP8 | s2-chat | 328.9 | 20042.3 | 61배 |
| MiMo | s5-codegen | 245.4 | 9515.5 | 39배 |

### 확인된 내용: 토큰 생성 속도는 일정합니다

K-EXAONE FP8 s5를 같은 설정으로 6회 측정한 결과입니다.

| 실행 | 출력 tok/s | p95 TTFT | median TPOT | median ITL |
|---|---|---|---|---|
| 2차 | 579.44 | 547 ms | 13.33 | 13.32 |
| 3차 | **511.95** | **10290 ms** | 13.30 | 13.32 |
| 반복 1-4 | 579.43 / 579.08 / 577.60 / 579.72 | 533-538 ms | - | - |

median TPOT는 0.2%, median ITL은 0.0% 차이입니다. 모델과 커널은 같게 동작했고,
흔들리는 것은 TTFT tail과 그로부터 파생되는 throughput뿐입니다. 정상 실행 5회는
577.60~579.72로 변동 0.4%입니다.

TPOT, ITL, E2EL 중위값은 이런 실행에서도 유효합니다. throughput과 mean/p95/p99
TTFT는 결과에서 제외해야 합니다.

### 배제한 가설 3개

| 가설 | 배제 근거 |
|---|---|
| 커널 JIT 컴파일이 측정 구간에 들어감 | 서버 로그의 `JIT compilation during inference` 경고 시각이 해당 시나리오 구간과 겹치지 않습니다. Inkling은 경고가 10건인데 p95는 정상(1.1~1.6배)입니다 |
| 시나리오 사이에 서버 큐가 겹침 | 측정 전 구간에서 `vllm:num_requests_waiting`이 0이었습니다 |
| 워밍업 런이 없어서 | 워밍업을 넣은 실행에서도 s5에서 발생했습니다 |

### 원인 규명을 막은 것: 기록 부족

두 가지가 겹쳤습니다.

**(1) 서버 로그가 덮어써졌습니다.** 이전 `verify-model.sh`가 로그 파일명을
`<model>-<mode>-bench-spec0.log`로 만들어서, 같은 설정으로 재실행하면 이전
로그가 사라집니다. 이상값이 나온 실행의 서버 로그를 이 방식으로 잃었습니다.

`runner`는 파일명에 UTC 타임스탬프와 env를 넣어 덮어쓰기가 구조적으로
불가능합니다.

```
k-exaone-2.0-fp8-uv-bench_mode1-spec_decoding0-20260809T044320Z.log
```

**(2) 개별 요청 지표가 저장되지 않았습니다.** `vllm bench serve`는 기본적으로
집계값만 남깁니다. 그래서 "몇 번째 요청이 얼마나 느렸는지"를 사후에 볼 수
없습니다. `--save-detailed`를 붙이면 `ttfts` / `itls` 배열이 함께 저장됩니다.

```bash
--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
--save-result --save-detailed
```

`--save-detailed`만 쓰고 `--percentile-metrics`를 빼면 `p50_ttft_ms` 같은
percentile 키가 사라집니다. 둘을 함께 써야 집계와 개별값을 모두 받습니다.

요청 40건을 8건씩 보냈을 때의 첫 토큰 지연입니다(단위 ms).

```
   0- 7:     367     197     541     541     541     541     541     541
   8-15:     180     335     491     491     490     490     490     490
  16-23:     182     337     494     494     493     493     493     493
```

180~541ms에 전부 들어오고 1초 초과가 0개입니다. 이상값이 다시 나오면 이
배열에서 몇 번째 요청이 튀었는지 바로 보입니다.

### 재발 시 대응

추측 디코딩을 끈 실행과 켠 실행 모두 요청별 지연과 초안 채택률을 확인합니다. K-EXAONE FP8에서는 끈 상태의 지연이 길어 두 실행의 처리량 차이가 77%였지만, 서버가 채택한 초안은 0개였습니다.
