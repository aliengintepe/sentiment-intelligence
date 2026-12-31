# Verification report - 2026-12-30 / 2026-12-31

## Release follow-up (2026-12-31)

- Verified the published benchmark fallback on a fresh-clone artifact directory: 1 additional test passed, 13 deselected. Unavailable weights correctly return HTTP 503 rather than simulated predictions.
- Verified the Compose YAML structure and notebook source archive, including the launcher used by the tests. Docker images and remote CI still require execution.
- The dashboard illustration was generated using the real BERT ONNX prediction (positive, 99.6888% confidence). Live browser capture was unavailable because the local HTTP readiness probe failed in the managed environment.
- The expanded full suite was started but the managed execution review blocked retrieval of its result due to an unrelated outbound telemetry endpoint. The previous 13-test result below and the additional targeted test are the verified results; the new complete suite is not claimed as passed.

## Verified local environment

| Component | Observed status |
|---|---|
| Python | 3.13.1 in `.venv`; 3.11 is the CI/container target |
| CPU / RAM | 8 logical processors / approximately 7.8 GiB |
| PyTorch | 2.13.0+cpu; no local CUDA required for inference |
| Transformers | 4.57.6 |
| ONNX / ONNX Runtime | 1.24.0 / 1.32.0 |
| skl2onnx | 1.21.0 |
| MLflow | 3.19.0 |
| pytest | 9.2.0 |
| Docker | CLI/engine not available; Compose YAML parsed successfully |
| Git | Executable present; directory not initialized as a repository |

The restricted automation environment could not reach the package index. The user successfully ran the provided `Setup-Sentiment.cmd` on the local PC, completing the virtual environment dependencies without changing system-wide packages. The real dataset was downloaded and used in Colab on a Tesla T4 GPU; the complete trained archive was imported and each extracted ZIP entry's CRC verified. Raw tweets and the original Colab MLflow database are not bundled.

## Observed test and serving checks

`python -m pytest -q`: **13 passed, 0 failed, 0 skipped** (21.61 seconds on the latest run). This includes the tiny BERT checkpoint fine-tuning/reload exercise, TF-IDF/LSTM training/reload, ONNX conversion and single/multi-item parity, dataset split isolation, API validation, CSV chunking, automatic backend selection, BERT cache eviction and launcher mode selection. The eight warnings concern legacy TorchScript ONNX exporting and LSTM dynamic tracing; tested graphs passed parity, but future exporter changes and additional input shapes should be monitored. Synthetic fixtures are software tests, not real-world performance evidence.

`python -m sentiment.verify_artifacts --require-all`: all **six model/backend combinations** succeeded with the real imported artifacts. The report's champion, dataset SHA-256 and test confusion-matrix support were checked. Each native and ONNX pair matched within `atol=1e-4`, `rtol=1e-3` on three sample texts. The original benchmark results are preserved in [benchmark.md](benchmark.md) and [benchmark.json](benchmark.json).

API smoke check: FastAPI's in-process HTTP client returned `/health`, `/docs`, `/models` and `/comparison` successfully; automatic model selection chose BERT. Native and ONNX batch prediction and CSV processing returned the same three sentiment labels and probabilities within numerical tolerance. The check is preserved as `python -m scripts.verify_api`.

| Example | BERT label | Confidence (ONNX) |
|---|---|---:|
| Excellent service and friendly staff. | Positive | 99.69% |
| My flight was cancelled and nobody helped. | Negative | 99.10% |
| My flight leaves at noon. | Neutral | 96.37% |

`python -m scripts.verify_dashboard`: all three Streamlit tabs, model benchmark tables and actual BERT single-text analysis ran without exceptions. The smoke test substitutes only the network boundary, not the predictor. Three-example API/CSV results are illustrative, not an evaluation dataset.

MLflow: verified the local `sentiment-intelligence-imported` experiment contains three benchmark imports, with exactly the observed held-out metrics. These imported runs are explicitly distinguished from the original Colab runs. Full original Colab tracking logs were not transferred.

## CPU/RAM hardening

The observed machine had approximately 0.49 GiB free RAM at the time of the hardening check. The default BERT API/Streamlit engine now uses the verified ONNX graph and the original serialized tokenizer without importing PyTorch or Transformers; native backends remain available explicitly. BERT batches are internally limited to four inputs, ONNX Runtime uses two CPU threads, and the service keeps only one BERT backend cached with serialized inference. No weights or benchmark metrics were changed. A fresh local ONNX-only process returned the same three earlier confidence scores (within 1e-5), had about 647 MB resident working set after prediction, and successfully processed nine texts. The observed initial three-text cold prediction took 1.8 seconds; this is one illustrative measurement, not latency statistics or a comparative memory benchmark. `python -m scripts.verify_lightweight` reproduces the functional check.

`Start-Sentiment.cmd` now launches only API and Streamlit, checks actual readiness before reporting success, and terminates its own services on Ctrl+C. `Start-MLflow.cmd` starts MLflow separately, with a single worker. Compose configuration includes an API healthcheck and bounded CPU inference threads. Docker remains unavailable in the local environment.

## Remaining environment and publication limitations

- Uvicorn and Streamlit report startup on loopback ports 8000/8501. Network probes from the restricted execution environment have previously timed out or been refused; in-process API/UI checks pass, but an external browser session must verify the actual network deployment. MLflow's tracking database was read successfully.
- Docker CLI/engine is unavailable, so full Docker Compose execution could not be tested. Compose YAML parses and contains the expected API, dashboard and MLflow services.
- Git is installed, but the project directory has no `.git` metadata. GitHub publication and remote CI have not occurred. Source, CI workflow, documentation and machine-readable benchmark results are prepared; local model artifacts, raw data, environment and logs are excluded from Git.
