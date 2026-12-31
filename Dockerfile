FROM python:3.11-slim AS serving
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements*.txt ./
RUN pip install -r requirements-onnx.txt
COPY sentiment sentiment
COPY dashboard.py .
COPY docs/benchmark.json docs/benchmark.json
EXPOSE 8000 8501
CMD ["uvicorn", "sentiment.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM serving AS training
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3" \
    && pip install -r requirements-train.txt
COPY scripts scripts

FROM python:3.11-slim AS tracking
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN pip install "mlflow>=2.18,<4"
COPY scripts/import_benchmark_mlflow.py scripts/import_benchmark_mlflow.py
COPY docs/benchmark.json docs/benchmark.json
EXPOSE 5000

# A plain `docker build .` produces the lightweight serving image.
FROM serving AS default
