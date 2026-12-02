[English](README.md) | 한국어

# Amazon Ergo

- Amazon FMR 전용 vLLM 빌드에서 MXFP4 MoE 가중치를 TP8과 EP8로 서빙합니다. 전역 어텐션의 KV 캐시는 FP8입니다. [Hugging Face](https://huggingface.co/Amazon-FMR/Ergo/tree/368c86648a928e769539f3f720a42aa85450d1eb)
- DSpark는 별도 초안 모델로 8토큰을 제안합니다. 동시 요청 32개에서 출력 처리량이 1,858.7에서 2,482.3 tok/s로 늘었습니다.

## 서빙

B200 8장 노드의 저장소 루트에서 실행합니다.

```bash
MODEL_ID=Amazon-FMR/Ergo REVISION=368c86648a928e769539f3f720a42aa85450d1eb bash scripts/download.sh
python3 -m runner current serve ergo-mxfp4
```

## 벤치마크

서빙 중이면 `Ctrl+C`로 종료합니다. 각 벤치마크가 자체 서버를 기동합니다.

DSpark를 켜기 전에 초안 모델도 다운로드합니다.

```bash
MODEL_ID=Amazon-FMR/Ergo-dspark REVISION=dd6ea892381880c614a3b6167efb37ebd6dc781f bash scripts/download.sh
```

```bash
python3 -m runner current bench ergo-mxfp4 --spec off
python3 -m runner current bench ergo-mxfp4 --spec on
```

[DSpark 끔](bench-results-spec-off/), [DSpark 켬](bench-results-spec-on/), [전체 결과](../../reports/2026-12-02-b200.md).
