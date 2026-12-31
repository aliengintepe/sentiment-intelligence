import argparse
from pathlib import Path

import numpy as np

from sentiment.runtime import Predictor


def export(directory):
    native = Predictor(directory)
    output = directory / "model.onnx"
    try:
        _export(native, directory, output)
    except Exception:
        output.unlink(missing_ok=True)
        raise


def _export(native, directory, output):
    if native.name == "tfidf":
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        graph = convert_sklearn(native.model, initial_types=[("features", FloatTensorType([None, len(native.vectorizer.vocabulary_)]))],
                                options={id(native.model): {"zipmap": False}}, target_opset=17)
        output.write_bytes(graph.SerializeToString())
    else:
        import torch
        from sentiment.models import BertLogits
        ids = torch.ones((1, native.meta["max_length"]), dtype=torch.long)
        model = native.model if native.name == "lstm" else BertLogits(native.model)
        inputs = (ids,) if native.name == "lstm" else (ids, torch.ones_like(ids))
        names = ["input_ids"] if native.name == "lstm" else ["input_ids", "attention_mask"]
        torch.onnx.export(model.eval(), inputs, str(output), input_names=names, output_names=["logits"],
                          dynamic_axes={name: {0: "batch"} for name in names + ["logits"]},
                          opset_version=17, dynamo=False)
    import onnx
    onnx.checker.check_model(str(output))
    samples = ["Excellent customer service!", "My flight was cancelled.", "The flight leaves at noon."]
    converted = Predictor(directory, "onnx")
    for batch in (samples[:1], samples):
        np.testing.assert_allclose(native.probabilities(batch), converted.probabilities(batch),
                                   atol=1e-4, rtol=1e-3)
    print(f"Exported {output}; parity verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--models", nargs="+", default=["tfidf", "lstm", "bert"], choices=["tfidf", "lstm", "bert"])
    args = parser.parse_args()
    for model in args.models:
        export(args.artifacts / model)
