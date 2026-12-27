import joblib
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.pydantic_models import Transaction

EXAMPLE = Transaction.model_config["json_schema_extra"]["example"]


@pytest.fixture
def client(trained, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(trained[0], path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as test_client:
        yield test_client


def test_predict_returns_probability(client):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    assert 0 <= response.json()["risk_probability"] <= 1


def test_predict_rejects_missing_field(client):
    body = {k: v for k, v in EXAMPLE.items() if k != "Amount"}
    assert client.post("/predict", json=body).status_code == 422


def test_api_refuses_to_start_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with pytest.raises(RuntimeError, match="No model"):
        with TestClient(app):
            pass
