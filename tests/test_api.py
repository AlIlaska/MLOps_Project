import numpy as np
import pytest
from fastapi.testclient import TestClient

from MLOps_Project.api import app, get_pipeline


@pytest.fixture
def client(pipeline, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_pipeline, lambda: pipeline)
    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, pipeline, splits):
    X_test = splits[4]
    response = client.post("/predict", json={"records": X_test.to_dict("records")})
    assert response.status_code == 200, response.text
    predictions = response.json()["predictions"]
    assert len(predictions) == len(X_test)
    np.testing.assert_allclose(predictions, pipeline.predict(X_test))


@pytest.mark.parametrize("records", [[], [{"month": 15}]])
def test_invalid_request(client, records):
    response = client.post("/predict", json={"records": records})
    assert response.status_code == 422
