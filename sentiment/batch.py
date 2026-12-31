"""Bounded CSV inference, shared by the dashboard and tests."""
import pandas as pd


def analyze_csv(frame, predict, column="text", batch_size=64):
    if column not in frame.columns:
        raise ValueError("CSV must contain a text column.")
    if not 1 <= len(frame) <= 5000 or not 1 <= batch_size <= 64:
        raise ValueError("Upload 1-5,000 rows; batch size must be 1-64.")
    values = frame[column].tolist()
    if any(not isinstance(v, str) or not v.strip() or len(v) > 5000 for v in values):
        raise ValueError("Every text must be a non-empty string of at most 5,000 characters.")
    predictions = []
    for i in range(0, len(values), batch_size):
        batch = values[i:i + batch_size]
        result = predict(batch)
        if len(result) != len(batch):
            raise ValueError("API returned an unexpected prediction count.")
        predictions.extend(result)
    output = frame.copy()
    output["sentiment_label"] = [p["label"] for p in predictions]
    output["sentiment_confidence"] = [p["confidence"] for p in predictions]
    for label in ("negative", "neutral", "positive"):
        output[f"probability_{label}"] = [p["probabilities"][label] for p in predictions]
    return output
