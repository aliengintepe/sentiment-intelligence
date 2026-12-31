import os
import hashlib

import pandas as pd
import requests
import streamlit as st
from sentiment.batch import analyze_csv

st.set_page_config(page_title="Sentiment Intelligence", page_icon="💬", layout="wide")
st.title("Sentiment Intelligence")
st.caption("Customer feedback analysis · English")
api = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def get(path):
    response = requests.get(api + path, timeout=10)
    response.raise_for_status()
    return response.json()


try:
    available = get("/models")
except requests.RequestException:
    st.error("API unavailable. Start FastAPI first.")
    st.stop()

try:
    champion = get("/comparison")["champion"]
except requests.RequestException:
    champion = None

ready = [item for item in available if item["native"] or item["onnx"]]
ready.sort(key=lambda item: item["name"] != champion)
if champion and not any(item["name"] == champion for item in ready):
    st.warning(f"Benchmark champion {champion.upper()} is not available for inference. Install its exported artifacts or select another available model.")

def engines(item):
    # Prefer the verified ONNX CPU runtime, retaining native inference as an option.
    return [name for name in ("onnx", "native") if item[name]]

predict_tab, csv_tab, benchmark_tab = st.tabs(["Analyze feedback", "Batch CSV", "Model benchmark"])
with predict_tab:
    trained = ready
    if not trained:
        st.info("No trained models available. Run the training command in README.")
    else:
        model = st.selectbox("Model", trained, format_func=lambda item: item["name"].upper())
        backend = st.radio("Inference engine", engines(model), horizontal=True)
        text = st.text_area("Customer feedback", placeholder="The flight was delayed but the staff were helpful.", max_chars=5000)
        if st.button("Analyze", type="primary", disabled=not text.strip()):
            try:
                response = requests.post(api + "/predict", json={"texts": [text], "model": model["name"], "backend": backend}, timeout=60)
                response.raise_for_status()
                result = response.json()["predictions"][0]
                left, right = st.columns([1, 2])
                left.metric("Sentiment", result["label"].title())
                left.metric("Model confidence", f"{result['confidence']:.1%}")
                right.bar_chart(pd.Series(result["probabilities"], name="Probability"))
                st.caption("Confidence is a model probability, not a guarantee of correctness.")
            except requests.RequestException as exc:
                st.error(f"Inference failed: {exc}")
with csv_tab:
    trained = ready
    if not trained:
        st.info("Train at least one model first.")
    else:
        csv_model = st.selectbox("Model", trained, format_func=lambda item: item["name"].upper(), key="csv_model")
        csv_backend = st.radio("Inference engine", engines(csv_model), key="csv_backend", horizontal=True)
        upload = st.file_uploader("Upload a CSV with a text column (up to 5,000 rows)", type=["csv"])
        csv_key = (hashlib.sha256(upload.getvalue()).hexdigest(), csv_model["name"], csv_backend) if upload else None
        if st.session_state.get("csv_key") != csv_key:
            st.session_state.pop("csv_results", None)
            st.session_state["csv_key"] = csv_key
        if upload and st.button("Analyze CSV", type="primary"):
            try:
                if upload.size > 10 * 1024 * 1024:
                    raise ValueError("CSV must be 10 MB or smaller.")
                frame = pd.read_csv(upload, nrows=5001)
                def predict_batch(texts):
                    response = requests.post(api + "/predict", json={"texts": texts, "model": csv_model["name"], "backend": csv_backend}, timeout=120)
                    response.raise_for_status()
                    return response.json()["predictions"]
                with st.spinner("Analyzing feedback..."):
                    output = analyze_csv(frame, predict_batch)
                st.session_state["csv_results"] = output
            except (requests.RequestException, ValueError, UnicodeError) as exc:
                st.session_state.pop("csv_results", None)
                st.error(f"CSV analysis failed: {exc}")
        if upload and "csv_results" in st.session_state:
            output = st.session_state["csv_results"]
            st.bar_chart(output.sentiment_label.value_counts())
            st.dataframe(output, use_container_width=True)
            st.download_button("Download results", output.to_csv(index=False), "sentiment-results.csv", "text/csv")
with benchmark_tab:
    try:
        report = get("/comparison")
        records = report["models"]
        if report["split"].get("dataset_kind") == "synthetic":
            st.warning("Synthetic smoke-test results — not a real-world performance benchmark.")
        st.subheader("Held-out test results")
        if not report["complete"] or len(records) < 3:
            st.warning("Partial benchmark — not all three models have been evaluated.")
        st.caption(f"Validation-selected model: {report['champion']} · test samples: {report['split']['test']}")
        table = pd.DataFrame([{"Model": name, "Accuracy": value["test"]["accuracy"],
                               "Macro Precision": value["test"].get("macro_precision"),
                               "Macro Recall": value["test"].get("macro_recall"),
                               "Macro F1": value["test"]["macro_f1"], "Weighted F1": value["test"]["weighted_f1"],
                               "P95 latency (ms)": value["latency_p95_ms"],
                               "Size (MB)": value["artifact_bytes"] / 1e6} for name, value in records.items()]).set_index("Model")
        st.dataframe(table, use_container_width=True)
        st.bar_chart(table[["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]])
        selected = st.selectbox("Confusion matrix", list(records))
        labels = ["negative", "neutral", "positive"]
        st.dataframe(pd.DataFrame(records[selected]["test"]["confusion_matrix"], index=labels, columns=labels).rename_axis("Actual / predicted"))
        st.dataframe(pd.DataFrame(records[selected]["test"]["classification_report"]).T)
    except requests.RequestException:
        st.info("Benchmark results will appear after training.")
