"""Exercise the ASGI app and CSV inference against imported real checkpoints."""
import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from sentiment.api import app
from sentiment.batch import analyze_csv


def verify():
    torch.set_num_threads(2)
    client = TestClient(app)
    assert client.get('/health').status_code == 200
    assert client.get('/docs').status_code == 200
    champion = client.get('/comparison').json()['champion']
    assert all(item['native'] and item['onnx'] for item in client.get('/models').json())
    texts = ["Excellent service and friendly staff.", "My flight was cancelled and nobody helped.", "My flight leaves at noon."]
    automatic = client.post('/predict', json={'texts': texts})
    automatic.raise_for_status()
    assert automatic.json()['model'] == champion
    assert automatic.json()['backend'] == 'onnx'
    probabilities = {}
    for backend in ('native', 'onnx'):
        response = client.post('/predict', json={'texts': texts, 'backend': backend})
        response.raise_for_status()
        body = response.json()
        assert body['model'] == champion
        probabilities[backend] = [list(result['probabilities'].values()) for result in body['predictions']]
        print(backend, [(result['label'], round(result['confidence'], 4)) for result in body['predictions']])
    np.testing.assert_allclose(probabilities['native'], probabilities['onnx'], rtol=1e-3, atol=1e-4)

    def predict_batch(batch):
        response = client.post('/predict', json={'texts': batch, 'model': champion, 'backend': 'onnx'})
        response.raise_for_status()
        return response.json()['predictions']

    result = analyze_csv(pd.DataFrame({'text': texts}), predict_batch)
    assert len(result) == len(texts)
    print(result[['text', 'sentiment_label', 'sentiment_confidence']].to_string(index=False))


if __name__ == '__main__':
    verify()
