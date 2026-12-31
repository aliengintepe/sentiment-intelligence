"""Run the Streamlit UI against real imported artifacts without a listening socket."""
import json
from unittest.mock import patch

import requests
import torch
from streamlit.testing.v1 import AppTest

from sentiment.api import Request, comparison, models, predict


def response(value):
    result = requests.Response()
    result.status_code = 200
    result._content = json.dumps(value).encode("utf-8")
    return result


def get(url, **kwargs):
    if url.endswith("/models"):
        return response(models())
    if url.endswith("/comparison"):
        return response(comparison())
    raise ValueError(f"Unexpected API URL: {url}")


def post(url, json=None, **kwargs):
    if not url.endswith("/predict"):
        raise ValueError(f"Unexpected API URL: {url}")
    return response(predict(Request(**json)))


def verify():
    torch.set_num_threads(2)
    with patch("requests.get", get), patch("requests.post", post):
        app = AppTest.from_file("dashboard.py").run(timeout=30)
        assert not app.exception, [e.message for e in app.exception]
        assert [tab.label for tab in app.tabs] == ["Analyze feedback", "Batch CSV", "Model benchmark"]
        assert len(app.dataframe) >= 3
        app.text_area[0].set_value("Excellent service and friendly staff.").run(timeout=30)
        app.button[0].click().run(timeout=30)
        assert not app.exception, [e.message for e in app.exception]
        assert any(metric.label == "Sentiment" for metric in app.metric)
        print("Dashboard in-process smoke test passed:", [(metric.label, metric.value) for metric in app.metric])


if __name__ == "__main__":
    verify()
