English | [한국어](README_ko.md)

# K-EXAONE-2.0-NVFP4

The ModelOpt NVFP4 checkpoint of K-EXAONE 2.0 has 750B total and 37B active parameters per token. It uses a quantization group size of 16 and a BF16 output layer.

[Hugging Face](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4/tree/360716a7e9cb1161906061d23fb9c68fe3767d6c) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=LGAI-EXAONE/K-EXAONE-2.0-750B-A37B-NVFP4 REVISION=360716a7e9cb1161906061d23fb9c68fe3767d6c bash scripts/download.sh
python3 -m runner current serve k-exaone-2.0-nvfp4
```

- vLLM `0.34.0`, TP8
- Use the API model name `k-exaone-2.0-nvfp4` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (1 draft token)

The container patches the loader to exclude `lm_head` from quantization. [Output-layer patch](../../scripts/patch-exaone-lm-head.sh)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify k-exaone-2.0-nvfp4
python3 -m runner current bench k-exaone-2.0-nvfp4
python3 -m runner current bench k-exaone-2.0-nvfp4 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 175.6 / 240.6 / - |
| S2 chat | 966.0 / 793.2 / - |
| S3 high load | 2,699.9 / 1,565.2 / - |
| S4 document summarization | 704.1 / 683.7 / - |
| S5 code generation | 1,070.6 / 1,142.3 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).
