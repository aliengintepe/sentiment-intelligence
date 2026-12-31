import json
import importlib.util
import os
from pathlib import Path

import joblib
import numpy as np

from sentiment.data import LABELS, normalize
from sentiment.text import encode_lstm_ids

MODEL_NAMES = ("tfidf", "lstm", "bert")


def backend_status(directory, name, backend):
    """Cheap readiness check: artifacts and optional runtime dependencies."""
    directory = Path(directory)
    required = ["metadata.json"]
    dependencies = []
    if name == "tfidf":
        required += ["vectorizer.joblib"]
        if backend == "native":
            required += ["classifier.joblib"]
    elif name == "lstm":
        required += ["vocab.json"]
        if backend == "native":
            required += ["weights.pt"]
            dependencies += ["torch"]
    elif name == "bert":
        required += ["transformer/config.json", "transformer/tokenizer.json"]
        if backend == "native":
            required += ["transformer/model.safetensors"]
            dependencies += ["torch", "transformers", "safetensors"]
        else:
            dependencies += ["tokenizers"]
    if backend == "onnx":
        required += ["model.onnx"]
        dependencies += ["onnxruntime"]
    missing_files = [path for path in required if not (directory / path).is_file()]
    missing_packages = [package for package in dependencies if importlib.util.find_spec(package) is None]
    return {"ready": not missing_files and not missing_packages,
            "missing_files": missing_files, "missing_packages": missing_packages}


class Predictor:
    def __init__(self, directory, backend="native"):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / "metadata.json").read_text(encoding="utf-8"))
        self.name = self.meta["model"]
        if self.meta["labels"] != LABELS:
            raise ValueError("Unsupported label order")
        self.backend = backend
        if backend not in ("native", "onnx"):
            raise ValueError("Unknown backend")
        if self.name == "tfidf":
            self.vectorizer = joblib.load(self.directory / "vectorizer.joblib")
            if backend == "native":
                self.model = joblib.load(self.directory / "classifier.joblib")
        elif self.name == "lstm":
            self.vocab = json.loads((self.directory / "vocab.json").read_text(encoding="utf-8"))
            if backend == "native":
                import torch
                from sentiment.models import LSTMClassifier
                self.model = LSTMClassifier(len(self.vocab) + 2)
                self.model.load_state_dict(torch.load(self.directory / "weights.pt", map_location="cpu", weights_only=True))
                self.model.eval()
        elif self.name == "bert":
            if backend == "native":
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "transformer", local_files_only=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.directory / "transformer", local_files_only=True, attn_implementation="eager")
                self.model.eval()
            else:
                from tokenizers import Tokenizer
                self.tokenizer = Tokenizer.from_file(str(self.directory / "transformer" / "tokenizer.json"))
                self.tokenizer.enable_truncation(max_length=self.meta["max_length"])
                pad_id = self.tokenizer.token_to_id("[PAD]")
                if pad_id is None:
                    raise ValueError("BERT tokenizer does not contain [PAD]")
                self.tokenizer.enable_padding(length=self.meta["max_length"], pad_id=pad_id, pad_token="[PAD]")
        else:
            raise ValueError("Unknown model")
        if backend == "onnx":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(8, int(os.getenv("SENTIMENT_THREADS", "2"))))
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            self.session = ort.InferenceSession(str(self.directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

    def probabilities(self, texts):
        texts = [normalize(text) for text in texts]
        if not texts:
            return np.empty((0, len(LABELS)), dtype=np.float32)
        # Keep transient attention activations bounded on 8 GB CPU machines.
        if self.name == "bert" and len(texts) > 4:
            return np.concatenate([self._probabilities(texts[i:i+4]) for i in range(0, len(texts), 4)])
        return self._probabilities(texts)

    def _probabilities(self, texts):
        if self.name == "tfidf":
            matrix = self.vectorizer.transform(texts)
            if self.backend == "native":
                return self.model.predict_proba(matrix)
            return self.session.run(["probabilities"], {"features": matrix.toarray().astype(np.float32)})[0]
        if self.backend == "onnx":
            if self.name == "lstm":
                inputs = {"input_ids": np.asarray(encode_lstm_ids(texts, self.vocab, self.meta["max_length"]), dtype=np.int64)}
            else:
                encoded = self.tokenizer.encode_batch(texts)
                inputs = {"input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                          "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64)}
            logits = self.session.run(["logits"], inputs)[0]
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            return exp / exp.sum(axis=1, keepdims=True)
        import torch
        if self.name == "lstm":
            from sentiment.models import encode_lstm
            inputs = {"input_ids": encode_lstm(texts, self.vocab, self.meta["max_length"])}
        else:
            inputs = dict(self.tokenizer(texts, padding="max_length", truncation=True, max_length=self.meta["max_length"], return_tensors="pt"))
            inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            if self.name == "lstm":
                logits = self.model(**inputs)
            else:
                logits = self.model(**inputs).logits
            return torch.softmax(logits, dim=1).numpy()

    def predict(self, texts):
        return [
            {"label": LABELS[int(row.argmax())], "confidence": float(row.max()),
             "probabilities": {label: float(p) for label, p in zip(LABELS, row)}}
            for row in self.probabilities(texts)
        ]
