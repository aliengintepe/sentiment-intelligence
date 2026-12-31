"""Confirm that default real BERT inference uses ONNX without importing Torch."""
import sys
import time

import numpy as np

from sentiment.api import Request, clear_predictors, predict


def verify():
    texts = ["Excellent service and friendly staff.", "My flight was cancelled and nobody helped.", "My flight leaves at noon."]
    try:
        start = time.perf_counter()
        response = predict(Request(texts=texts))
        print("Cold inference seconds:", round(time.perf_counter() - start, 2))
        assert response["model"] == "bert" and response["backend"] == "onnx"
        values = [item["confidence"] for item in response["predictions"]]
        assert [item["label"] for item in response["predictions"]] == ["positive", "negative", "neutral"]
        assert np.isfinite(values).all()
        assert "torch" not in sys.modules and "transformers" not in sys.modules
        batch = predict(Request(texts=texts * 3))
        assert len(batch["predictions"]) == 9
        print("Lightweight ONNX-only model inference and 9-text batch passed.")
    finally:
        clear_predictors()


if __name__ == "__main__":
    verify()
