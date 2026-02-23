FROM python:3.10-slim

WORKDIR /app
COPY pyproject.toml /app/
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir .

COPY src /app/src
ENV PYTHONPATH=/app

CMD ["python", "-m", "src.worker.ingest"]