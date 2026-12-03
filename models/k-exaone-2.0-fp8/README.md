English | [한국어](README_ko.md)

# K-EXAONE-2.0-FP8

This 78-layer MoE model has 750B total and 37B active parameters per token. DeepGEMM runs the block-scaled FP8 E4M3 weights (128 × 128). CUDA graphs are enabled for decoding.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8/tree/b219707595c1330a95964abf9a06e38dae2f062c) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-FP8 REVISION=b219707595c1330a95964abf9a06e38dae2f062c bash scripts/download.sh
python3 -m runner current serve k-exaone-2.0-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `k-exaone-2.0-fp8` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (1 draft token)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify k-exaone-2.0-fp8
python3 -m runner current bench k-exaone-2.0-fp8
python3 -m runner current bench k-exaone-2.0-fp8 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 84.4 / 77.6 / - |
| S2 chat | 469.1 / 407.1 / - |
| S3 high load | 1,305.8 / 1,172.1 / - |
| S4 document summarization | 243.0 / 295.4 / - |
| S5 code generation | 501.6 / 392.3 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).

Across 40 long prompts, p95 time to first token was 7,054.8 ms on the first run and 788.7 ms after restarting the server. [Both runs](../../reports/2026-12-02-b200.md#k-exaone-fp8-장문-입력-재측정)
