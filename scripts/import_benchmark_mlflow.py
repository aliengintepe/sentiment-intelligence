"""Import observed Colab metrics into a local MLflow store (not the original runs)."""
import argparse
import hashlib
import json
from pathlib import Path


def import_report(path, tracking_uri):
    import mlflow

    payload = path.read_bytes()
    report = json.loads(payload)
    if not report.get("complete") or report["split"].get("dataset_kind") != "real":
        raise ValueError("Only a complete real benchmark can be imported.")
    fingerprint = hashlib.sha256(payload).hexdigest()
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("sentiment-intelligence-imported")
    for name, record in report["models"].items():
        existing = mlflow.search_runs([experiment.experiment_id], filter_string=f"tags.import_sha256 = '{fingerprint}' AND tags.model_name = '{name}'")
        if not existing.empty:
            print(f"Already imported: {name}")
            continue
        with mlflow.start_run(run_name=f"imported-{name}"):
            mlflow.set_tags({"source": "colab-benchmark-import", "import_sha256": fingerprint,
                             "model_name": name, "original_run": "not-transferred",
                             "validation_champion": str(name == report["champion"]).lower()})
            mlflow.log_params({**report["split"], "model": name})
            if name == "tfidf":
                mlflow.log_params({"C": record["training"]["selected"]["C"],
                                   "ngram_range": str(record["training"]["selected"]["ngram_range"])})
            else:
                mlflow.log_params({k:v for k,v in record["training"].items() if k != "history"})
                for epoch in record["training"]["history"]:
                    mlflow.log_metric("epoch_validation_macro_f1", epoch["validation_macro_f1"], step=epoch["epoch"])
            for split in ("validation", "test"):
                mlflow.log_metrics({f"{split}_{k}": v for k,v in record[split].items() if isinstance(v, (float, int))})
            mlflow.log_metrics({k:v for k,v in record.items() if isinstance(v,(float,int))})
            mlflow.log_artifact(str(path), artifact_path="observed_colab_benchmark")
        print(f"Imported observed benchmark metrics: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("docs/benchmark.json"))
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()
    import_report(args.report, args.tracking_uri)
