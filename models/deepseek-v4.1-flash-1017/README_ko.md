[English](README.md) | 한국어

# DeepSeek-V4.1-Flash-1017

- vLLM 0.34.0에서 MXFP4 MoE 가중치와 MXFP8 dense 계층을 TP8로 서빙합니다. 텍스트 모드를 사용하며 Engram 테이블은 CPU 메모리에 둡니다. [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
- DSpark는 5토큰을 제안합니다. 동시 요청 32개에서 처리량은 3,818.3에서 4,158.1 tok/s로, 첫 토큰 지연 p95는 189.4에서 1,345.3 ms로 늘었습니다.

## 서빙

B200 8장 노드의 저장소 루트에서 실행합니다.

```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017 REVISION=08c8657f02291e11b6f6b63e0e16014f8e748518 bash scripts/download.sh
python3 -m runner current serve deepseek-v4.1-flash-1017
```

## 벤치마크

서빙 중이면 `Ctrl+C`로 종료합니다. 각 벤치마크가 자체 서버를 기동합니다.

```bash
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec off
python3 -m runner current bench deepseek-v4.1-flash-1017 --spec on
```

[DSpark 끔](bench-results-spec-off/), [DSpark 켬](bench-results-spec-on/), [전체 결과](../../reports/2026-12-02-b200.md).
