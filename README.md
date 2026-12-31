# Sentiment Intelligence

An end-to-end, three-class customer feedback classification project comparing classical machine learning, recurrent neural networks, and transformer fine-tuning. Inference is local; no external AI API is required.

[![CI](https://github.com/aliengintepe/sentiment-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/aliengintepe/sentiment-intelligence/actions/workflows/ci.yml)

**Technology:** Python · scikit-learn · PyTorch · Hugging Face Transformers · FastAPI · Streamlit · ONNX Runtime · MLflow · Docker · GitHub Actions

## Dashboard

![Dashboard interface preview with an actual BERT prediction](docs/dashboard-preview.png)

Illustrated dashboard preview based on a verified prediction from the trained BERT ONNX model; not a live browser screenshot. The dashboard provides interactive sentiment analysis, confidence and class probabilities, CSV batch analysis, model comparison charts and confusion matrices.

After cloning, the dashboard can display the published benchmark immediately. Live prediction requires locally trained or imported model artifacts; raw tweets and weights are not distributed in this repository.

## Models

| Model | Approach | Expected trade-off |
| --- | --- | --- |
| TF-IDF + Logistic Regression | Word unigrams/bigrams and balanced class weights | Lightweight, interpretable baseline |
| LSTM | Learned embeddings, recurrent sequence encoder, weighted loss | Learns word order; trained from scratch |
| BERT | Fine-tuning a pretrained BERT encoder and classification head | Contextual representations; higher compute |

The champion is chosen by validation macro-F1; held-out test results report generalization. A real benchmark was completed on the pinned airline dataset using a Colab T4 GPU for neural training. All models used the same cleaned, stratified split.

## Real benchmark results

14,248 cleaned examples: 9,973 training, 2,137 validation, 2,138 held-out test. Seed: 42.

| Model | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | Test weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 74.27% | 80.26% | 74.02% | 74.16% | 74.09% | 80.27% |
| LSTM | 72.31% | 78.53% | 73.42% | 70.28% | 71.38% | 78.52% |
| **BERT (champion)** | **81.42%** | **85.41%** | **80.90%** | **80.91%** | **80.87%** | **85.51%** |

BERT was selected on validation data and improves test accuracy by 5.15 percentage points over TF-IDF. The lightweight baseline remains a practical alternative for CPU-only deployments. See [the detailed benchmark report](docs/benchmark.md) and [machine-readable results](docs/benchmark.json) for confusion matrices, timing, class-level scores and provenance. These results apply to English airline feedback, not unrestricted or Turkish text.

## Architecture

```mermaid
flowchart LR
    A[Airline feedback CSV] --> B[Normalize / deduplicate]
    B --> C[Stratified 70/15/15 split]
    C --> D[TF-IDF + LR]
    C --> E[LSTM]
    C --> F[BERT fine-tuning]
    D --> G[Metrics and MLflow]
    E --> G
    F --> G
    G --> H[Local model artifacts]
    H --> I[ONNX export and parity check]
    H --> J[FastAPI]
    I --> J
    J --> K[Streamlit dashboard / CRM client]
```

## Run locally (Windows PowerShell)

Python **3.11** is the CI/container target; Python 3.12 is also a reasonable local choice when supported wheels are available. Python 3.13 may not have compatible wheels for all optional dependencies. Use a virtual environment rather than modifying global Python.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Download [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (CrowdFlower/Figure Eight, CC BY-NC-SA 4.0). The downloader retrieves the public Hugging Face mirror, verifies its SHA-256, and refuses to overwrite a different file. The dataset and its license are separate from the project code; do not redistribute raw tweets or trained derivatives for commercial use without checking the applicable terms. You can also pass a local CSV with columns `text` and `label` and these English labels: negative, neutral, positive.

```powershell
python scripts/download_dataset.py
```

```powershell
# Train the three models on the same split. BERT checkpoint downloads once.
python -m sentiment.train --data data/Tweets.csv --dataset-kind real --tune

# Run in background (logs and PID printed)
PowerShell -ExecutionPolicy Bypass -File scripts/train-background.ps1 -NoMLflow

# Quick baseline only; no MLflow required
python -m sentiment.train --models tfidf --no-mlflow --device cpu --threads 2 --tune --dataset-kind real

# Export all trained models to ONNX and check numerical parity
python -m sentiment.export

# Run tests
python -m pytest -q
# Standard-library runner if pytest is unavailable
python -m unittest discover -s tests -v
```

Open separate terminal windows for the optional services:

```powershell
uvicorn sentiment.api:app --port 8000
streamlit run dashboard.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 --workers 1
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- MLflow: http://localhost:5000

For an imported benchmark archive on Windows, `python -m sentiment.verify_artifacts` reports actual model and backend readiness. Run `scripts/setup-local.ps1` to install the inference dependencies in `.venv` without changing global Python; add `-InstallTrainingTools` for MLflow, training, export and test packages. Alternatively, `Setup-Sentiment.cmd` performs the full installation with verification. This also imports the observed benchmark metrics into a local MLflow experiment explicitly labeled as imported results (the original Colab tracking store is not included). Double-click `Start-Sentiment.cmd` to launch the API and dashboard with HTTP readiness checks; keep its console open or minimize it and press Ctrl+C to stop those services. `Start-MLflow.cmd` launches the experiment viewer only when needed, reducing memory use. For all services together, `python -m scripts.launch_local --mode all` is also supported. These installation steps require access to a package index.

For a tracking server, pass `--tracking-uri http://localhost:5000` to the training command. Training and export produce local files, and API reload requires restarting the process after changing artifacts.

## CPU or cloud GPU workflow

The local machine needs no dedicated GPU to develop, test, train TF-IDF/LSTM, or perform inference. For an 8 GB RAM system, keep the neural batch size and thread count low. Full BERT training is best run remotely on a GPU when available; CPU BERT is supported but may be slow.

```powershell
python -m sentiment.train --models tfidf lstm --device cpu --threads 2 --batch-size 16 --max-length 64 --lstm-epochs 3 --tune --no-mlflow --dataset-kind real
```

For the full benchmark, open `notebooks/train_colab.ipynb` in [Google Colab](https://colab.research.google.com/), select a GPU runtime, and run all cells. The notebook contains a source snapshot, installs dependencies, downloads and validates the dataset, runs tests, trains all three candidates with a common split, verifies ONNX parity and downloads `sentiment-artifacts.zip` (no raw data). GPU availability is not guaranteed. Extract the trusted archive into the repository root, then restart FastAPI. Regenerate the notebook after code changes with `python scripts/build_notebook.py`. On Kaggle, use the same CLI with GPU selected and the dataset attached or downloaded.

## Docker

```powershell
docker compose up --build
# Optional MLflow tracking server (persistent volume)
docker compose --profile tracking up -d mlflow
# Optional CPU training with a downloaded dataset; GPU Colab is recommended for BERT.
docker compose --profile training run --rm trainer python -m sentiment.train --dataset-kind real --device cpu --tune --tracking-uri http://mlflow:5000
docker compose --profile training run --rm trainer python -m sentiment.export
docker compose restart api
docker compose down
```

Docker Desktop or a Docker Engine with the Compose plugin is required. The default API/dashboard image uses the lightweight ONNX runtime and does not install PyTorch; native neural inference and training belong to the optional training image. Import trusted exported artifacts into `artifacts/` before starting inference. This is a local development deployment, not an authenticated public service. The GitHub Actions workflow builds and smoke-tests the serving containers; local Docker execution is not yet verified.

## API

`POST /predict`

```json
{
  "texts": ["The staff were incredibly helpful.", "My flight was cancelled."],
  "model": "tfidf",
  "backend": "native"
}
```

The response contains sentiment, confidence (maximum class probability), and the three label probabilities per text. Omit `model` or set it to `auto` to use the validation-selected champion. Omit `backend` or set it to `auto` to prefer ONNX when exported and ready, otherwise use native inference of the same model. Explicit `native` and `onnx` requests remain supported. Unknown/untrained models are not silently replaced. Batch requests accept 1-64 texts, with a maximum 5,000 characters each. The dashboard also accepts a CSV containing a `text` column (up to 5,000 rows), submits bounded batches and exports labeled results.

For low-memory CPU serving, the ONNX path uses NumPy and the serialized tokenizer directly, without importing PyTorch or Transformers. Neural BERT inputs are internally processed in groups of at most four; the API serializes requests and keeps only one BERT backend loaded at a time. ONNX Runtime uses two CPU threads by default (`SENTIMENT_THREADS` overrides this within 1–8). A serving-only installation can use `requirements-onnx.txt` rather than the full training environment. The ONNX-only path retains the same trained model and label order; no quantization or retraining has been applied.

- `GET /health`: process liveness
- `GET /models`: trained artifacts, available runtime backends and missing dependency information
- `GET /comparison`: local benchmark when present, otherwise the published benchmark; does not imply model files are installed

## Evaluation and reproducibility

- Normalized text duplicates and conflicting duplicate annotations are removed before splitting.
- Seeded stratified 70/15/15 split. TF-IDF vocabulary and LSTM vocabulary are fitted only on train data.
- Optional TF-IDF tuning evaluates six n-gram/regularization combinations using validation only; neural learning rates, epochs and batch size are configurable, with validation checkpoint selection.
- LSTM and BERT retain the checkpoint with highest validation macro-F1; comparison selects the champion on validation only.
- Accuracy, macro precision/recall/F1, weighted F1, log loss, per-class precision/recall/F1, confusion matrix, CPU single-text warmed latency (20 repetitions), training duration and artifact sizes.
- Dataset SHA-256, split sizes, seed and run parameters are retained. Exact deep-learning reproducibility is not guaranteed across hardware and package versions.
- ONNX graphs contain the classifier, with tokenization/TF-IDF preprocessing retained separately. Export runs native-vs-ONNX numerical checks using three sample texts.
- Smoke tests use generated synthetic text only to validate software behavior; they are **not** a real-world performance benchmark.
- Airline tweets are English and domain-specific. General CRM feedback and Turkish require separately evaluated datasets; no performance claim transfers automatically.

## Repository layout

```
sentiment/         data, models, training, metrics, inference, API, export
tests/             unit and smoke/integration tests
data/              dataset instructions (raw data ignored)
artifacts/         model weights, run metadata, comparison report (ignored)
scripts/           background training
notebooks/         self-contained cloud GPU training notebook
dashboard.py       Streamlit client
.github/workflows/ CI
Dockerfile         container image
compose.yaml       API, dashboard, MLflow
```

## Roadmap

1. Completed: obtain the agreed airline CSV, train all three candidates in Colab and preserve real benchmark results.
2. Add error analysis (negation, sarcasm, short comments), confidence calibration and per-class recall.
3. Add ONNX quantization and measure parity, CPU memory and inference throughput on a representative batch.
4. Fine-tune a Turkish checkpoint such as BERTurk on a licensed Turkish sentiment dataset and evaluate language/domain shift.
5. Integrate the local sentiment endpoint or ONNX Runtime with SmartSupportCRM's .NET backend; retain Gemini for unrelated tasks if needed.
6. Add model registry/promotion, versioned data and monitoring as a separate production phase.

## Current verification

See [the verification report](docs/verification.md) for the observed test results and remaining blockers. The real benchmark and trained models were imported locally; raw tweets and large weights are intentionally excluded from Git. All three native and ONNX CPU inference paths have passed numerical parity checks with the actual checkpoints, the original full test suite passed 13/13, and the BERT champion was verified through the API, CSV inference and Streamlit. The lightweight default ONNX path also passed a nine-text batch without loading PyTorch or Transformers. A new fresh-clone benchmark test passed separately; the expanded 14-test suite is included in CI. Docker execution and remote GitHub CI have not been verified locally. Synthetic smoke-test results are not real performance metrics.
