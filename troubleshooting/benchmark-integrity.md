# 벤치마크 수치를 신뢰할 수 있게 만들기

여러 모델과 spec on/off, uv/Docker 조합을 자동 측정하면 실행은 성공했지만 결과가 잘못된
경우가 생길 수 있습니다. 실제로 확인한 사례 10건과 이를 방지하는 검사를 정리했습니다.

## 체크리스트

측정 전

- 대상 포트에 다른 서버가 응답하지 않는지 (`curl /v1/models`가 비어야 합니다. 남아 있으면 그 서버의 수치를 재게 됩니다: 사례 1)
- 직전 서버 프로세스가 사라지고 GPU 메모리가 2 GiB 미만으로 돌아왔는지 (사례 3)
- 출력 디렉터리에 이전 실행의 JSON과 로그가 남아 있지 않은지 (사례 2), venv 내부 경로가 현재 폴더 위치와 일치하는지 (사례 8)

측정 후

- 결과 JSON의 `runner_meta`가 기대한 구성인지 (vLLM 버전, `serve_env`, KV 크기), 서버 로그 파일명 타임스탬프가 그 측정의 것인지
- `python -m runner summary <dir>`에 경고가 없는지 (p95/p50 TTFT 5배 초과. 초과하면 그 세트의 throughput은 쓰지 않습니다: 사례 9, 10)
- 추측 디코딩 on이면 ITL/TPOT가 1.1을 넘는지. 1.0이면 MTP가 실제로 켜지지 않은 것이고, 이 값이 스텝당 실제 토큰 수입니다
- 같은 구성을 최소 2회 측정해 throughput이 재현되는지 (정상 실행 실측: Inkling spec-off 134.26 → 134.44로 0.2% 일치, K-EXAONE s5 5회 577.60~579.72로 0.4% 일치)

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

한 시나리오가 실패하면 그 파일만 없는 게 아니라, 이전 실행의 파일이 그대로
남습니다. 나중에 요약할 때 서로 다른 구성의 수치가 한 표에 섞입니다.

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

명령줄을 매칭하는 방식은 모두 검사 프로세스 자신을 셉니다. 서버가 하나도
없을 때 실측한 값입니다.

| 방법 | 결과 |
|---|---|
| `ps -eo cmd \| grep -c 'VLLM::'` | 4 (grep 자신 포함) |
| `pgrep -c -f 'VLLM::.*'` | 2 |
| **`ps -eo comm \| grep -c '^VLLM'`** | **0 (정확)** |

vLLM 워커는 프로세스 이름을 `VLLM::Worker_TP0` 형태로 바꿔 달기 때문에
`comm`(실행 파일 이름) 기준이 통합니다.

## 사례 5: 기동 초기 상태를 종료로 오판 (worker fork 지연)

`vllm serve`가 API 서버를 띄우고 워커를 fork하기까지 시간이 걸립니다. 그 구간에는
`pgrep`도 안 잡히고 로그도 잠시 정체될 수 있어 "프로세스가 사라졌다"로 오판합니다
(실측: 30초 시점에 오판해서, 실제로는 정상 로딩 중이던 서버를 실패로 기록).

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

실측으로 `exit 2`만 나오고 아무 메시지가 없었습니다. Python에서는 예외가 메시지를
들고 올라오므로 이 부류의 실패가 구조적으로 사라집니다.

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

p95/p50 TTFT가 크게 벌어지는 현상에는 성질이 다른 두 원인이 있습니다.
요청별 TTFT(`--save-detailed`)를 보면 구분됩니다.

### 원인 A: chunked prefill (정상 동작)

입력 4,000토큰 시나리오(S4)에서만 나타납니다. 요청별 TTFT를 보면 값이 쌍으로
같습니다.

```
   0- 7:    598    277    598   1215    907    907   1215   1366
   8-15:    242   2794   2794   3088   3088   5429   5428   5716
  16-23:    251    548    548    837    837    935    935   1086
```

chunked prefill이 여러 요청을 같은 스텝에 묶어 처리하므로 그 요청들이 동일한
시각에 첫 토큰을 받습니다. 서버 큐(`vllm:num_requests_waiting`)는 전 구간 0입니다.

측정된 p95/p50 비율입니다.

| 시나리오 | 입력 | GLM-5.2 | K-EXAONE | MiMo |
|---|---|---|---|---|
| S1, S2, S3, S5 | 200-300 | 1.0-1.2배 | 1.0-1.2배 | 1.1-1.4배 |
| **S4** | **4,000** | **5.9배** | **1.6배** | **8.4배** |

긴 입력 시나리오는 임계값을 따로 둬야 합니다. `runner/results.py`가 S4에만
10배 임계값을 적용합니다(다른 시나리오는 5배).

### 원인 B: 추측 디코딩을 켠 배치 (throughput은 TPOT로 검증)

MTP on + 높은 concurrency에서 첫 웨이브가 느려집니다. GLM S3(c=32)의 예입니다.

```
  웨이브1: min=    63 med=  7997 max=  8250   ← 여기만 느림
  웨이브2: min=   288 med=   730 max= 15413
  웨이브3: min=   288 med=   429 max=   752
  웨이브4: min=   287 med=   292 max=   819
```

이 경우 throughput을 버릴 필요는 없습니다. 최대 지연이 duration의 20%이고, throughput
하락(-76.4%)의 실제 원인은 median TPOT가 16.43 → 39.41ms로 2.4배 느려진 것입니다.
median TPOT는 TTFT tail에 영향받지 않으므로 독립적인 교차 검증이 됩니다.

`runner`는 최대 지연이 duration의 25% 미만이면 "TPOT로 교차 검증하세요"로,
그 이상이면 "신뢰할 수 없습니다"로 다르게 안내합니다.

## 사례 10: 같은 설정인데 throughput이 재현되지 않음 [미해결]

> **상태: 미해결.** 가장 오래 붙잡은 문제이고 원인을 아직 특정하지 못했습니다.
> 아래는 확정된 사실과 배제한 가설의 기록이며, 재발 시 이 지점부터 이어서 조사하세요.
> 현재는 근본 원인 수정이 아니라 이상값 탐지와 지표 선별로 대응하고 있습니다.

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

정상 실행의 개별 TTFT는 이렇게 나옵니다(40요청, c=8이라 8개씩 웨이브).

```
   0- 7:     367     197     541     541     541     541     541     541
   8-15:     180     335     491     491     490     490     490     490
  16-23:     182     337     494     494     493     493     493     493
```

180~541ms에 전부 들어오고 1초 초과가 0개입니다. 이상값이 다시 나오면 이
배열에서 몇 번째 요청이 튀었는지 바로 보입니다.

### 재발 시 대응

앞의 체크리스트(2회 측정, p95/p50 5배 임계값)가 1차 방어선입니다. 추가로 주의할
것은 spec on/off 비교입니다. off를 먼저 재고 on을 나중에 재는 순서라면, off만
이상값을 맞으면 추측 디코딩이 실제보다 좋아 보입니다. K-EXAONE에서 acceptance
rate 실측 0.0%인데도 +77%가 나왔던 것이 이 경우입니다.
