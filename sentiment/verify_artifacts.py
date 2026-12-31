"""Verify imported training report, artifact readiness and actual predictions."""
import json
from pathlib import Path

import numpy as np

from sentiment.runtime import MODEL_NAMES, Predictor, backend_status


def verify(root=Path("artifacts")):
    report = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    if not report["complete"] or set(report["models"]) != set(MODEL_NAMES):
        raise ValueError("Complete three-model benchmark required")
    champion = max(report["models"], key=lambda k: report["models"][k]["validation"]["macro_f1"])
    if champion != report["champion"]:
        raise ValueError("Champion does not match validation metrics")
    samples = ["Excellent service and friendly staff.", "My flight was cancelled and nobody helped.", "My flight leaves at noon."]
    status = {}
    for name in MODEL_NAMES:
        directory = root / name
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if meta["dataset_sha256"] != report["split"]["dataset_sha256"]:
            raise ValueError(f"Dataset mismatch for {name}")
        if sum(map(sum, report["models"][name]["test"]["confusion_matrix"])) != report["split"]["test"]:
            raise ValueError(f"Incorrect test support for {name}")
        status[name] = {}
        probabilities = {}
        for backend in ("native", "onnx"):
            state = backend_status(directory, name, backend)
            if state["ready"]:
                result = Predictor(directory, backend).probabilities(samples)
                if result.shape != (len(samples), 3) or not np.isfinite(result).all():
                    raise ValueError(f"Invalid probabilities for {name}/{backend}")
                np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-5)
                probabilities[backend] = result
                state["predictions"] = result.argmax(axis=1).tolist()
            status[name][backend] = state
        if len(probabilities) == 2:
            np.testing.assert_allclose(probabilities["native"], probabilities["onnx"], atol=1e-4, rtol=1e-3)
            status[name]["parity"] = "passed"
    return {"champion": champion, "models": status}


if __name__ == '__main__':
    import argparse
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-all', action='store_true', help='Fail if any native or ONNX backend is unavailable.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = verify()
    print(json.dumps(result, indent=2))
    if args.require_all and any(not status[backend]["ready"] for status in result["models"].values() for backend in ("native", "onnx")):
        raise SystemExit("Some model runtimes are unavailable.")
