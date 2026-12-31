import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
SEED = 42


def normalize(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    return " ".join(text.split())


def read_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path).rename(columns={"airline_sentiment": "label"})
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("CSV must contain text and airline_sentiment (or label).")
    frame = frame[["text", "label"]].dropna().copy()
    frame["label"] = frame.label.astype(str).str.strip().str.lower()
    frame["text"] = frame.text.astype(str).map(normalize)
    if not set(frame.label).issubset(LABELS):
        raise ValueError("Unexpected sentiment labels.")
    frame = frame[frame.text.str.len() > 0]
    frame["key"] = frame.text.str.casefold()
    # Remove conflicting annotations and duplicate text before splitting.
    valid = frame.groupby("key").label.transform("nunique") == 1
    return frame[valid].drop_duplicates("key").drop(columns="key").reset_index(drop=True)


def split_data(frame, seed=SEED):
    if set(frame.label) != set(LABELS) or frame.label.value_counts().min() < 10:
        raise ValueError("After cleaning, each of negative, neutral and positive must have at least 10 unique examples.")
    train, holdout = train_test_split(frame, test_size=0.30, stratify=frame.label, random_state=seed)
    validation, test = train_test_split(holdout, test_size=0.50, stratify=holdout.label, random_state=seed)
    if any(set(part.label) != set(LABELS) for part in (train, validation, test)):
        raise ValueError("Every split must contain all three classes; supply more data.")
    return train, validation, test


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
