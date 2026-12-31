# Real dataset benchmark

Source: the user-executed Colab T4 run on 2026-12-30, imported from `sentiment-artifacts.zip`. This is an observed held-out benchmark, not a synthetic fixture. The exact structured results are in [benchmark.json](benchmark.json).

Dataset: Tweets.csv; SHA-256 `ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e`. Seed 42; 9,973 train, 2,137 validation, 2,138 test (14,248 total cleaned records). The raw dataset is not included.

Validation-selected champion: **BERT**. The held-out test set is used only for reporting.

| Model | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | Test weighted F1 | Train (s) | CPU p95 latency (ms) | Native artifact (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TFIDF | 0.7427 | 0.8026 | 0.7402 | 0.7416 | 0.7409 | 0.8027 | 13.84 | 0.94 | 1.26 |
| LSTM | 0.7231 | 0.7853 | 0.7342 | 0.7028 | 0.7138 | 0.7852 | 15.10 | 1.00 | 3.15 |
| BERT | 0.8142 | 0.8541 | 0.8090 | 0.8091 | 0.8087 | 0.8551 | 581.44 | 235.66 | 438.91 |

Latency is a warmed single-text native CPU benchmark measured inside Colab, not on the local PC. Artifact size is native (before ONNX export). Training used CPU for TF-IDF and CUDA T4 for LSTM/BERT.

## Confusion matrices (held-out test)

Rows = true label; columns = predicted label.

### TFIDF

| Actual / predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 1198 | 112 | 50 |
| Neutral | 116 | 280 | 49 |
| Positive | 44 | 51 | 238 |

### LSTM

| Actual / predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 1199 | 135 | 26 |
| Neutral | 128 | 284 | 33 |
| Positive | 54 | 83 | 196 |

### BERT

| Actual / predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 1239 | 98 | 23 |
| Neutral | 84 | 326 | 35 |
| Positive | 22 | 50 | 261 |

## Interpretation

BERT improves test accuracy by 5.15 percentage points over TF-IDF, and test macro F1 by 6.79 percentage points. TF-IDF is a much smaller, faster native CPU baseline. The domain is English airline feedback, not general or Turkish sentiment. The test set is imbalanced and neutral remains challenging. The results are specific to this dataset, split, and training configuration.

BERT and ONNX model files were received. All three native and ONNX CPU inference paths subsequently passed local parity checks with the trusted trained artifacts. Serving validation is tracked separately in verification.md.
