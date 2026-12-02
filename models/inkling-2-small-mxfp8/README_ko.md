[English](README.md) | 한국어

# Inkling-2-Small-MXFP8

- vLLM `0.35.0rc1.dev16+g1b7ddf0ef`에서 MXFP8 MoE 가중치를 TP8로 서빙합니다. 추론 출력과 도구 호출에는 `inkling` 파서를 사용합니다. [Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8/tree/14f2cb29a5d0f4c1fda8f645fa339e936c2147a2)
- DSpark는 7토큰을 제안합니다. 단일 요청에서 처리량이 271.3에서 359.6 tok/s로 늘었고, 동시 요청 32개에서는 3,587.3에서 3,254.5 tok/s로 줄었습니다.

## 서빙

B200 8장 노드의 저장소 루트에서 실행합니다.

```bash
MODEL_ID=thinkingmachines/Inkling-2-Small-MXFP8 REVISION=14f2cb29a5d0f4c1fda8f645fa339e936c2147a2 bash scripts/download.sh
python3 -m runner current serve inkling-2-small-mxfp8
```

## 벤치마크

서빙 중이면 `Ctrl+C`로 종료합니다. 각 벤치마크가 자체 서버를 기동합니다.

```bash
python3 -m runner current bench inkling-2-small-mxfp8 --spec off
python3 -m runner current bench inkling-2-small-mxfp8 --spec on
```

[DSpark 끔](bench-results-spec-off/), [DSpark 켬](bench-results-spec-on/), [전체 결과](../../reports/2026-12-02-b200.md).
