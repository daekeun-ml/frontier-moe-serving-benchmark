English | [한국어](README_ko.md)

# Ring-2.6-1T-FP8

This reasoning model has 1T total and 50B active parameters per token. It combines linear attention and MLA with dynamic per-token FP8 quantization.

[Hugging Face](https://huggingface.co/inclusionAI/Ring-2.6-1T/tree/2314abdf9e380b7fa7b4b79369ceb5f69cc46b32) | [Requirements](../../README.md#requirements) | [Client example](client_example.py)

## Run with Docker

Run from the repository root. The download script uses `hf` or `uvx` on the host.

```bash
MODEL_ID=inclusionAI/Ring-2.6-1T REVISION=2314abdf9e380b7fa7b4b79369ceb5f69cc46b32 bash scripts/download.sh
python3 -m runner current serve ring-2.6-1t-fp8
```

- vLLM `0.34.0`, TP8
- Use the API model name `ring-2.6-1t` (`http://127.0.0.1:8000/v1`)
- Decoding options are off (default), MTP (1 draft token)

The `ling3` parser handles reasoning and XML tool calls. With MTP, the runner patches linear attention to receive the accepted-token count. [vLLM change](https://github.com/vllm-project/vllm/pull/70956) | [Verification](bench-results-current-mtp/smoke.json)

## Verify and benchmark

Stop `serve` with `Ctrl+C` first. Both `verify` and `bench` start their own server.

```bash
python3 -m runner current verify ring-2.6-1t-fp8
python3 -m runner current bench ring-2.6-1t-fp8
python3 -m runner current bench ring-2.6-1t-fp8 --use-mtp
```

## Output throughput by scenario

Throughput is the total number of output tokens the server generates per second. [Compare all 12 models](../../README.md#model-comparison-results)

| Scenario | Output tok/s (off / MTP / DSpark)[^unsupported] |
|---|---:|
| S1 single request | 83.7 / 72.3 / - |
| S2 chat | 414.0 / 279.0 / - |
| S3 high load | 790.8 / 690.0 / - |
| S4 document summarization | 272.0 / 207.2 / - |
| S5 code generation | 464.9 / 278.3 / - |

[^unsupported]: `-` means unsupported for this model in the current vLLM runtime.

Saved runs ([off](bench-results-current-spec-off/) / [MTP](bench-results-current-mtp/)).
