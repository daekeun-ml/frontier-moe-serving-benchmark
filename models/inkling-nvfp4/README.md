English | [한국어](README_ko.md)

# Inkling-NVFP4

This multimodal MoE model has 975B total and 41B active parameters per token. It uses relative attention, short convolutions, and ModelOpt NVFP4 weights with a group size of 16.

[Hugging Face](https://huggingface.co/thinkingmachines/Inkling-NVFP4/tree/42a75a99a40eb2ba1e0717db6357a0bf15205044) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=thinkingmachines/Inkling-NVFP4 REVISION=42a75a99a40eb2ba1e0717db6357a0bf15205044 bash scripts/download.sh
python3 -m runner current serve inkling-nvfp4
```

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef`, TP8
- Use the API model name `inkling-nvfp4` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (1 draft token)

The 0.35 nightly fixes CUDA error 700 during FA4 warmup on 0.34.0. MTP loads one of the checkpoint’s eight BF16 draft layers. [MTP patch](../../scripts/patch-inkling-mtp.sh)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify inkling-nvfp4
python3 -m runner current bench inkling-nvfp4
python3 -m runner current bench inkling-nvfp4 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 171.3 / 233.6 / - |
| S2 chat | 1,001.3 / 1,284.1 / - |
| S3 high load | 2,869.4 / 3,475.3 / - |
| S4 document summarization | 702.7 / 800.8 / - |
| S5 code generation | 998.2 / 1,370.2 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).
