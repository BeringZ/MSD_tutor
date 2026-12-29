FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLM_MODE=auto \
    AUDIT_LOG_PATH=/app/runs/audit_traces.jsonl \
    DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --shell /bin/bash appuser

COPY app.py ./
COPY msd_harness ./msd_harness
COPY templates ./templates
COPY data ./data
COPY processed_results ./processed_results
COPY eval ./eval
COPY scripts ./scripts

RUN mkdir -p /app/runs && chown -R appuser:appuser /app/runs /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
