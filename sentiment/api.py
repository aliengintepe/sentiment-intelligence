import json
import os
import logging
import threading
import gc
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from sentiment.runtime import MODEL_NAMES, Predictor, backend_status

app = FastAPI(title="Sentiment Intelligence", version="0.1.0")
logger = logging.getLogger(__name__)
Model = Literal["auto", "tfidf", "lstm", "bert"]
Backend = Literal["auto", "native", "onnx"]


def artifact_root():
    return Path(os.getenv("ARTIFACT_DIR", "artifacts"))


class Request(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)
    model: Model = "auto"
    backend: Backend = "auto"

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, texts):
        if any(not text.strip() or len(text) > 5000 for text in texts):
            raise ValueError("Each text must contain 1–5000 characters.")
        return texts


@lru_cache(maxsize=4)
def _load_small_predictor(root, model, backend):
    return Predictor(Path(root) / model, backend)


_inference_lock = threading.RLock()
_bert_slot = None


def load_predictor(root, model, backend):
    global _bert_slot
    with _inference_lock:
        if model != "bert":
            return _load_small_predictor(root, model, backend)
        key = (root, model, backend)
        if _bert_slot is None or _bert_slot[0] != key:
            # Release the 400 MB+ checkpoint/session before constructing the other backend.
            _bert_slot = None
            gc.collect()
            _bert_slot = (key, Predictor(Path(root) / model, backend))
        return _bert_slot[1]


def clear_predictors():
    global _bert_slot
    with _inference_lock:
        _bert_slot = None
        _load_small_predictor.cache_clear()
        gc.collect()


load_predictor.cache_clear = clear_predictors


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    root = artifact_root()
    items = []
    for name in MODEL_NAMES:
        native = backend_status(root / name, name, "native")
        onnx = backend_status(root / name, name, "onnx")
        items.append({"name": name, "native": native["ready"], "onnx": onnx["ready"],
                      "trained": (root / name / "metadata.json").is_file(),
                      "native_status": native, "onnx_status": onnx})
    return items


@app.get("/comparison")
def comparison():
    path = artifact_root() / "comparison.json"
    # Expose the published benchmark on fresh clones without implying that
    # its model weights are installed. Local experiment results take priority.
    if not path.is_file():
        path = Path(__file__).resolve().parents[1] / "docs" / "benchmark.json"
    if not path.is_file():
        raise HTTPException(404, "Train models before requesting comparison.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(request: Request):
    root = artifact_root().resolve()
    name = request.model
    backend = request.backend
    try:
        if name == "auto":
            name = json.loads((root / "comparison.json").read_text(encoding="utf-8"))["champion"]
            if name not in MODEL_NAMES:
                raise ValueError("Invalid champion")
        if backend == "auto":
            backend = "onnx" if backend_status(root / name, name, "onnx")["ready"] else "native"
    except (FileNotFoundError, ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
        logger.warning("Model unavailable: %s/%s (%s)", name, request.backend, type(exc).__name__)
        raise HTTPException(503, "Requested model/backend is unavailable. Train or export it first.") from exc
    # This local CPU deployment serializes requests so two large BERT sessions
    # cannot be loaded or evaluated concurrently.
    with _inference_lock:
        try:
            predictor = load_predictor(str(root), name, backend)
        except (FileNotFoundError, ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
            logger.warning("Model unavailable: %s/%s (%s)", name, backend, type(exc).__name__)
            raise HTTPException(503, "Requested model/backend is unavailable. Train or export it first.") from exc
        try:
            predictions = predictor.predict(request.texts)
        except Exception as exc:
            logger.exception("Inference failed for %s/%s", name, backend)
            raise HTTPException(500, "Inference failed.") from exc
        finally:
            del predictor
    logger.info("Prediction: model=%s backend=%s count=%d", name, backend, len(predictions))
    return {"model": name, "backend": backend, "predictions": predictions}
