# Delivery roadmap

Goal: a reproducible, honest three-class NLP portfolio project, not merely a notebook with an accuracy number.

| Phase | Deliverable | Exit condition |
|---|---|---|
| 1 — Data | Licensed airline feedback CSV, verified SHA-256, deterministic cleaned and stratified splits | All classes in each split, no exact normalized duplicate leakage |
| 2 — Baseline | TF-IDF with Logistic Regression and six validation trials | Real held-out metrics and tuned configuration stored |
| 3 — Neural | LSTM and pretrained BERT fine-tuning on the identical split | Validation-selected checkpoints and test metrics recorded |
| 4 — Benchmark | Macro-F1 champion, per-class precision/recall, confusion matrices, latency, model size | Complete comparison.json backed by real runs |
| 5 — Serving | Native and ONNX inference, FastAPI, Swagger, health and comparison endpoints | Native/ONNX numerical parity, valid batch output and API error handling |
| 6 — Product | Streamlit live analysis, confidence, comparisons and CSV download | End-to-end verification using trained artifacts |
| 7 — MLOps/release | MLflow records, Docker Compose, CI, English README and limitations | Tests run with all dependencies, container smoke check, GitHub-ready release |

Compute strategy: CPU for development, baseline, small LSTM and inference; a GPU notebook for full BERT training. No paid GPU allocation is assumed. Store models and benchmark reports locally after remote training; raw dataset and large artifacts are excluded from Git.
