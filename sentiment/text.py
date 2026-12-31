"""Lightweight recurrent-model preprocessing shared by native and ONNX inference."""
import re
from collections import Counter


def tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def vocabulary(texts, limit=20000):
    counts = Counter(token for text in texts for token in tokens(text))
    return {token: i + 2 for i, (token, _) in enumerate(counts.most_common(limit - 2))}


def encode_lstm_ids(texts, vocab, length):
    rows = []
    for text in texts:
        ids = [vocab.get(t, 1) for t in tokens(text)][:length] or [1]
        rows.append(ids + [0] * (length - len(ids)))
    return rows
