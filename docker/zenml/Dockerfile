FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "zenml[server]==0.93.3" \
    psycopg2-binary==2.9.9

# Pre-install MLflow ZenML integration
RUN zenml integration install mlflow -y --no-deps 2>/dev/null || true

WORKDIR /zenml
EXPOSE 8080

# Keep container running - ZenML store is handled via PostgreSQL
CMD ["sh", "-c", "python -m http.server 8080 --bind 0.0.0.0"]
