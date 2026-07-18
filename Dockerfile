FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY config ./config
COPY schemas ./schemas
COPY agents ./agents
COPY rag ./rag
COPY orchestration ./orchestration
COPY api ./api
COPY frontend ./frontend
COPY evals ./evals
COPY scripts ./scripts
COPY entrypoint.sh ./entrypoint.sh

RUN pip install --no-cache-dir -e ".[dev]"

RUN mkdir -p /app/data/chroma /app/data/audit /app/data/memos
RUN chmod +x /app/entrypoint.sh

ENV PYTHONUNBUFFERED=1
EXPOSE 8000 8501

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
