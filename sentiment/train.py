import argparse
import json
import random
import time
import logging
from contextlib import nullcontext
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid

from sentiment.data import LABELS, SEED, fingerprint, read_data, split_data
from sentiment.metrics import evaluate
from sentiment.runtime import MODEL_NAMES, Predictor

logger = logging.getLogger(__name__)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def targets(frame):
    return frame.label.map({label: i for i, label in enumerate(LABELS)}).to_numpy()


def train_tfidf(train, validation, directory, args):
    grid = ParameterGrid({"ngram_range": [(1, 1), (1, 2)], "C": [0.1, 1.0, 5.0]}) if getattr(args, "tune", False) else [{"ngram_range": (1, 2), "C": 1.0}]
    trials, best = [], -1
    for params in grid:
        candidate = TfidfVectorizer(ngram_range=params["ngram_range"], max_features=20000, sublinear_tf=True)
        matrix = candidate.fit_transform(train.text)
        fitted = LogisticRegression(C=params["C"], max_iter=1000, class_weight="balanced", random_state=args.seed)
        fitted.fit(matrix, targets(train))
        score = evaluate(targets(validation), fitted.predict_proba(candidate.transform(validation.text)))["macro_f1"]
        trials.append({**params, "validation_macro_f1": score})
        if score > best:
            best, vectorizer, classifier = score, candidate, fitted
    joblib.dump(vectorizer, directory / "vectorizer.joblib")
    joblib.dump(classifier, directory / "classifier.joblib")
    return {"selected": {"ngram_range": vectorizer.ngram_range, "C": classifier.C}, "trials": trials}


def train_neural(name, train, validation, directory, args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from sentiment.models import LSTMClassifier, encode_lstm, vocabulary

    torch.manual_seed(args.seed)
    requested = getattr(args, "device", "auto")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or a GPU notebook.")
    device = torch.device("cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(getattr(args, "threads", 2))
    logger.info("Training %s on %s", name, device)
    if name == "lstm":
        vocab = vocabulary(train.text)
        write_json(directory / "vocab.json", vocab)
        model = LSTMClassifier(len(vocab) + 2)
        def encode(frame):
            return (encode_lstm(frame.text, vocab, args.max_length),)
        rate = getattr(args, "lstm_lr", 1e-3)
        epochs = args.lstm_epochs
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.bert_checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.bert_checkpoint, num_labels=3, id2label=dict(enumerate(LABELS)),
            label2id={label: i for i, label in enumerate(LABELS)}, attn_implementation="eager")
        def encode(frame):
            output = tokenizer(frame.text.tolist(), padding="max_length", truncation=True,
                               max_length=args.max_length, return_tensors="pt")
            return output["input_ids"], output["attention_mask"]
        rate = getattr(args, "bert_lr", 2e-5)
        epochs = args.bert_epochs
    def loader(frame, shuffle):
        return DataLoader(TensorDataset(*encode(frame), torch.tensor(targets(frame), dtype=torch.long)),
                          batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))
    train_loader, val_loader = loader(train, True), loader(validation, False)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    counts = np.bincount(targets(train), minlength=3)
    weights = torch.tensor(len(train) / (3 * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    def forward(batch):
        if name == "lstm":
            return model(batch[0])
        return model(input_ids=batch[0], attention_mask=batch[1]).logits
    best_score, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = [value.to(device) for value in batch]
            optimizer.zero_grad()
            loss = loss_fn(forward(batch), batch[-1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        probabilities = []
        with torch.inference_mode():
            for batch in val_loader:
                probabilities.extend(torch.softmax(forward([v.to(device) for v in batch]), dim=1).cpu().numpy())
        score = evaluate(targets(validation), probabilities)["macro_f1"]
        history.append({"epoch": epoch + 1, "validation_macro_f1": score})
        print(f"{name} epoch {epoch + 1}/{epochs}: validation macro F1={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.cpu()
    if name == "lstm":
        torch.save(model.state_dict(), directory / "weights.pt")
    else:
        model.save_pretrained(directory / "transformer")
        tokenizer.save_pretrained(directory / "transformer")
    return {"learning_rate": rate, "epochs": epochs, "device": str(device), "history": history}


def experiment(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    frame = read_data(args.data)
    train, validation, test = split_data(frame, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset_hash = fingerprint(args.data)
    split = {"dataset_sha256": dataset_hash, "seed": args.seed,
             "train": len(train), "validation": len(validation), "test": len(test),
             "dataset_kind": getattr(args, "dataset_kind", "user-provided"),
             "dataset_name": args.data.name}
    write_json(args.output / "split.json", split)
    (args.output / "comparison.json").unlink(missing_ok=True)
    mlflow = None
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(args.tracking_uri or "sqlite:///mlflow.db")
        mlflow.set_experiment("sentiment-intelligence")
    results = {}
    for name in args.models:
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        # A failed retraining must not advertise an old ONNX export.
        (directory / "model.onnx").unlink(missing_ok=True)
        (directory / "metadata.json").unlink(missing_ok=True)
        with mlflow.start_run(run_name=name) if mlflow else nullcontext():
            start = time.perf_counter()
            if name == "tfidf":
                training = train_tfidf(train, validation, directory, args)
            else:
                training = train_neural(name, train, validation, directory, args)
            duration = time.perf_counter() - start
            meta = {"model": name, "labels": LABELS, "max_length": args.max_length, **split}
            write_json(directory / "metadata.json", meta)
            predictor = Predictor(directory)
            def predict_frame(frame):
                texts = frame.text.tolist()
                return np.concatenate([predictor.probabilities(texts[i:i + args.batch_size]) for i in range(0, len(texts), args.batch_size)])
            validation_metrics = evaluate(targets(validation), predict_frame(validation))
            test_metrics = evaluate(targets(test), predict_frame(test))
            sample = test.text.iloc[0]
            predictor.probabilities([sample])
            times = []
            for _ in range(20):
                started = time.perf_counter()
                predictor.probabilities([sample])
                times.append((time.perf_counter() - started) * 1000)
            record = {"validation": validation_metrics, "test": test_metrics, "training": training,
                      "train_seconds": duration, "latency_p50_ms": float(np.median(times)),
                      "latency_p95_ms": float(np.percentile(times, 95)),
                      "artifact_bytes": sum(p.stat().st_size for p in directory.rglob("*") if p.is_file() and p.name != "metrics.json")}
            write_json(directory / "metrics.json", record)
            results[name] = record
            if mlflow:
                mlflow.log_params({**split, "model": name, "max_length": args.max_length,
                                   "batch_size": args.batch_size, "bert_checkpoint": args.bert_checkpoint,
                                   "lstm_epochs": args.lstm_epochs, "bert_epochs": args.bert_epochs})
                if name == "tfidf":
                    mlflow.log_params({"tfidf_C": training["selected"]["C"], "tfidf_ngram_range": str(training["selected"]["ngram_range"])})
                else:
                    mlflow.log_params({"device": training["device"], "learning_rate": training["learning_rate"]})
                    for epoch in training["history"]:
                        mlflow.log_metric("epoch_validation_macro_f1", epoch["validation_macro_f1"], step=epoch["epoch"])
                mlflow.log_metrics({"test_" + k: v for k, v in test_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_metrics({"validation_macro_f1": validation_metrics["macro_f1"],
                                    "train_seconds": duration, "latency_p50_ms": record["latency_p50_ms"]})
                mlflow.log_artifacts(str(directory), artifact_path="model")
            print(f"{name}: test macro F1={test_metrics['macro_f1']:.4f}", flush=True)
            # Save partial progress even if a later model fails.
            champion = max(results, key=lambda key: results[key]["validation"]["macro_f1"])
            write_json(args.output / "comparison.json", {"split": split, "models": results, "champion": champion,
                       "complete": len(results) == len(args.models), "requested_models": args.models})
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare on one stratified split.")
    parser.add_argument("--data", type=Path, default=Path("data/Tweets.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lstm-epochs", type=int, default=5)
    parser.add_argument("--bert-epochs", type=int, default=3)
    parser.add_argument("--bert-checkpoint", default="bert-base-uncased")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tune", action="store_true", help="Search TF-IDF n-grams and regularization on validation data.")
    parser.add_argument("--lstm-lr", type=float, default=1e-3)
    parser.add_argument("--bert-lr", type=float, default=2e-5)
    parser.add_argument("--dataset-kind", choices=["user-provided", "real", "synthetic"], default="user-provided")
    args = parser.parse_args()
    if min(args.max_length, args.batch_size, args.lstm_epochs, args.bert_epochs, args.threads) < 1 or min(args.lstm_lr, args.bert_lr) <= 0:
        parser.error("Lengths, batch size and epochs must be positive.")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    experiment(parse_args())
