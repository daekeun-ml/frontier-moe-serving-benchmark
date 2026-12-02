ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# LMCache 0.5.8 pins the telemetry API below vLLM's minimum. These
# single-node profiles use vLLM's local KV cache and its bundled NCCL.
RUN uv pip uninstall --system lmcache && \
    uv pip install --system --no-cache \
        opentelemetry-api==1.45.3 \
        opentelemetry-sdk==1.45.3 \
        opentelemetry-exporter-otlp==1.45.3 \
        opentelemetry-exporter-prometheus==0.66b3
