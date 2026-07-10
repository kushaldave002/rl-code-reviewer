# Dockerfile for RL Code Reviewer API (CPU-only serving image)
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch wheel first (much smaller than the CUDA default)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only copy what the serving path actually needs at runtime
COPY serving/ ./serving/
COPY agent/ ./agent/
COPY llm/ ./llm/
COPY env/ ./env/
COPY models/ ./models/

ENV PYTHONPATH=/app
ENV PORT=8000
ENV PYTHONUNBUFFERED=1
ENV USE_MOCK_GENERATOR=false

# Expose port
EXPOSE 8000

# Health check using the /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the API server (Render injects $PORT at runtime)
CMD ["sh", "-c", "uvicorn serving.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
