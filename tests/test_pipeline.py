import importlib.util
import asyncio
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from sentiment.data import LABELS, normalize, read_data, split_data
from sentiment.metrics import evaluate
from sentiment.runtime import Predictor
from sentiment.train import experiment


def fixture(path):
    templates = {"negative": "Awful delay and terrible flight", "neutral": "Flight scheduled at gate",
                 "positive": "Wonderful service and excellent flight"}
    pd.DataFrame([{"text": f"{text} number {i}", "airline_sentiment": label}
                  for label, text in templates.items() for i in range(30)]).to_csv(path, index=False)


def asgi_request(payload):
    from sentiment.api import app
    async def request():
        messages = []
        body = json.dumps(payload).encode()
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}
        async def send(message):
            messages.append(message)
        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                   "method": "POST", "scheme": "http", "path": "/predict", "raw_path": b"/predict",
                   "query_string": b"", "headers": [(b"content-type", b"application/json")],
                   "client": ("127.0.0.1", 1234), "server": ("localhost", 8000)}, receive, send)
        return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))
    return asyncio.run(request())


class PipelineTests(unittest.TestCase):
    def test_http_validation(self):
        """Exercise the ASGI request path without an HTTP client dependency."""
        self.assertEqual(asgi_request({"texts": [""]})[0], 422)
        self.assertEqual(asgi_request({"texts": ["good"] * 65})[0], 422)

    def test_fresh_clone_benchmark_without_weights(self):
        from sentiment.api import comparison, models
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ARTIFACT_DIR": tmp}):
            self.assertEqual(comparison()["champion"], "bert")
            self.assertTrue(comparison()["complete"])
            self.assertFalse(any(item["native"] or item["onnx"] for item in models()))
            self.assertEqual(asgi_request({"texts": ["Example"]})[0], 503)

    def test_normalization(self):
        self.assertEqual(normalize(" @airline  not happy https://example.com "), "USER not happy URL")

    def test_stratification_and_no_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            fixture(path)
            splits = split_data(read_data(path))
            for split in splits:
                self.assertEqual(set(split.label), set(LABELS))
            self.assertEqual(sum(map(len, splits)), 90)
            self.assertFalse(set(splits[0].text) & set(splits[1].text))
            self.assertFalse(set(splits[0].text) & set(splits[2].text))
            self.assertFalse(set(splits[1].text) & set(splits[2].text))

    def test_duplicate_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            pd.DataFrame({"text": ["Same", "same", "unique", "unique"], "label": ["negative", "positive", "neutral", "neutral"]}).to_csv(path, index=False)
            self.assertEqual(read_data(path).text.tolist(), ["unique"])

    def test_metrics(self):
        scores = evaluate([0, 1, 2], np.eye(3))
        self.assertEqual(scores["macro_f1"], 1)
        self.assertEqual(scores["macro_precision"], 1)
        self.assertEqual(scores["macro_recall"], 1)
        self.assertEqual(scores["confusion_matrix"], np.eye(3, dtype=int).tolist())

    def test_missing_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 10"):
            split_data(pd.DataFrame({"text": ["one"], "label": ["positive"]}))

    def test_csv_batch_order_and_validation(self):
        from sentiment.batch import analyze_csv
        sizes = []
        def predict(texts):
            sizes.append(len(texts))
            return [{"label": "positive", "confidence": 0.8,
                     "probabilities": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}} for _ in texts]
        frame = pd.DataFrame({"text": [f"feedback {i}" for i in range(130)]})
        result = analyze_csv(frame, predict)
        self.assertEqual(sizes, [64, 64, 2])
        self.assertEqual(result.text.tolist(), frame.text.tolist())
        self.assertEqual(result.sentiment_label.tolist(), ["positive"] * 130)
        with self.assertRaises(ValueError):
            analyze_csv(pd.DataFrame({"text": [None]}), predict)

    def test_tfidf_tuning(self):
        from sentiment.train import train_tfidf
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fixture.csv"
            fixture(path)
            train, validation, _ = split_data(read_data(path))
            report = train_tfidf(train, validation, root, Namespace(seed=42, tune=True))
            self.assertEqual(len(report["trials"]), 6)
            chosen = next(t for t in report["trials"] if t["C"] == report["selected"]["C"] and t["ngram_range"] == report["selected"]["ngram_range"])
            self.assertEqual(chosen["validation_macro_f1"], max(t["validation_macro_f1"] for t in report["trials"]))

    def test_bert_backend_cache_evicts_on_switch(self):
        from sentiment.api import load_predictor
        load_predictor.cache_clear()
        try:
            with patch("sentiment.api.Predictor", side_effect=lambda directory, backend: object()) as factory:
                first = load_predictor("unused", "bert", "onnx")
                self.assertIs(first, load_predictor("unused", "bert", "onnx"))
                second = load_predictor("unused", "bert", "native")
                self.assertIsNot(first, second)
                self.assertIsNot(first, load_predictor("unused", "bert", "onnx"))
                self.assertEqual(factory.call_count, 3)
        finally:
            load_predictor.cache_clear()

    def test_launcher_service_modes(self):
        from scripts.launch_local import service_specs
        for mode, expected in [("app", ["api", "dashboard"]), ("mlflow", ["mlflow"]), ("all", ["api", "dashboard", "mlflow"])]:
            args = Namespace(mode=mode, api_port=8000, dashboard_port=8501, mlflow_port=5000)
            self.assertEqual([spec[0] for spec in service_specs(args)], expected)

    def test_lstm_shapes(self):
        import torch
        from sentiment.models import LSTMClassifier, encode_lstm, vocabulary
        vocab = vocabulary(["a great flight", "terrible service"])
        tensor = encode_lstm(["unseen words", "a great flight"], vocab, 8)
        self.assertEqual(tuple(tensor.shape), (2, 8))
        self.assertEqual(tuple(LSTMClassifier(len(vocab) + 2)(tensor).shape), (2, 3))

    def test_training_reload_and_api(self):
        from sentiment.api import Request, health, load_predictor, predict, comparison
        from pydantic import ValidationError
        from fastapi import HTTPException
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path, output = Path(tmp) / "fixture.csv", Path(tmp) / "models"
            fixture(path)
            args = Namespace(data=path, output=output, models=["tfidf", "lstm"], seed=42,
                             max_length=12, batch_size=16, lstm_epochs=1, bert_epochs=1,
                             bert_checkpoint="bert-base-uncased", tracking_uri=None, no_mlflow=True)
            experiment(args)
            for name in args.models:
                probabilities = Predictor(output / name).probabilities(["excellent flight", "awful delay"])
                self.assertEqual(probabilities.shape, (2, 3))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
            with patch.dict(os.environ, {"ARTIFACT_DIR": str(output)}):
                self.assertEqual(health()["status"], "ok")
                automatic = predict(Request(texts=["good flight", "awful flight"]))
                self.assertEqual(len(automatic["predictions"]), 2)
                self.assertEqual(automatic["model"], comparison()["champion"])
                status, body = asgi_request({"texts": ["great flight", "awful delay"], "model": "auto"})
                self.assertEqual(status, 200)
                self.assertEqual(body["model"], comparison()["champion"])
                self.assertEqual(len(body["predictions"]), 2)
                self.assertEqual(asgi_request({"texts": ["good"], "model": "bert"})[0], 503)
                with self.assertRaises(HTTPException) as error:
                    predict(Request(texts=["good flight"], model="bert"))
                self.assertEqual(error.exception.status_code, 503)
                with self.assertRaises(ValidationError):
                    Request(texts=[" "])
                if importlib.util.find_spec("httpx"):
                    from fastapi.testclient import TestClient
                    from sentiment.api import app
                    client = TestClient(app)
                    self.assertEqual(client.get("/health").status_code, 200)
                    self.assertEqual(client.post("/predict", json={"texts": [""]}).status_code, 422)
                    self.assertEqual(client.post("/predict", json={"texts": ["good"]}).status_code, 200)
            load_predictor.cache_clear()
            if all(importlib.util.find_spec(p) for p in ("onnx", "onnxruntime", "skl2onnx")):
                from sentiment.export import export
                for name in args.models:
                    export(output / name)
                with patch.dict(os.environ, {"ARTIFACT_DIR": str(output)}):
                    automatic = predict(Request(texts=["good flight"]))
                    self.assertEqual(automatic["backend"], "onnx")
                    self.assertEqual(automatic["model"], comparison()["champion"])
                load_predictor.cache_clear()

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers not installed")
    def test_bert_finetuning_local_checkpoint(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
        from sentiment.models import BertLogits
        torch.set_num_threads(1)
        model = BertForSequenceClassification(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                                                           num_attention_heads=2, intermediate_size=32, num_labels=3))
        ids = torch.ones((2, 8), dtype=torch.long)
        self.assertEqual(tuple(BertLogits(model)(ids, ids).shape), (2, 3))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "flight", "awful", "wonderful",
                     "service", "delay", "scheduled", "number", "gate"]
            words += [str(i) for i in range(50 - len(words))]
            (checkpoint / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
            BertTokenizerFast(vocab_file=str(checkpoint / "vocab.txt")).save_pretrained(checkpoint)
            model.save_pretrained(checkpoint)
            path = root / "fixture.csv"
            fixture(path)
            experiment(Namespace(data=path, output=root / "output", models=["bert"], seed=42,
                                  max_length=12, batch_size=16, lstm_epochs=1, bert_epochs=1,
                                  bert_checkpoint=str(checkpoint), tracking_uri=None, no_mlflow=True))
            probabilities = Predictor(root / "output" / "bert").probabilities(["wonderful service"])
            self.assertEqual(probabilities.shape, (1, 3))
            if all(importlib.util.find_spec(p) for p in ("onnx", "onnxruntime")):
                from sentiment.export import export
                export(root / "output" / "bert")


if __name__ == "__main__":
    unittest.main()
