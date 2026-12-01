FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data \
    MODEL_CACHE_DIR=/models

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[ui]"

# Bake the ONNX embedding and reranker models into the image so containers start fast and offline.
RUN finsight warmup

COPY ui ./ui

RUN useradd --create-home --uid 1000 finsight \
    && mkdir -p /app/data \
    && chown -R finsight:finsight /app /models
USER finsight

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "finsight.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
