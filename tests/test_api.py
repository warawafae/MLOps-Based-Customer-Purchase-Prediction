"""API contract tests. The model is replaced by a stub, so no MLflow server is needed."""
import mlflow.sklearn
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

VALID_VISITOR = {
    "Administrative": 2, "Administrative_Duration": 50.0,
    "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 30, "ProductRelated_Duration": 900.0,
    "BounceRates": 0.01, "ExitRates": 0.03, "PageValues": 12.5, "SpecialDay": 0.0,
    "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
    "VisitorType": "Returning_Visitor", "Weekend": True,
}


class StubModel:
    def predict(self, df):
        return np.array([1])

    def predict_proba(self, df):
        return np.array([[0.2, 0.8]])


class BrokenModel(StubModel):
    def predict(self, df):
        raise RuntimeError("model exploded")


def make_client(monkeypatch, model):
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: model)
    return TestClient(app)


@pytest.fixture
def client(monkeypatch):
    with make_client(monkeypatch, StubModel()) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info_names_the_registered_model(client):
    body = client.get("/model-info").json()
    assert body["model_name"] == "purchase-intention-model"
    assert body["model_uri"].startswith("models:/")


def test_predict_returns_class_and_probabilities(client):
    response = client.post("/predict", json=VALID_VISITOR)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["probability_purchase"] <= 1
    assert body["probability_purchase"] + body["probability_no_purchase"] == pytest.approx(1)


@pytest.mark.parametrize("field, value", [
    ("Administrative", -3),
    ("BounceRates", 3.5),
    ("Month", "Smarch"),
    ("VisitorType", "Alien"),
    ("Browser", 0),
])
def test_invalid_values_are_rejected_with_422(client, field, value):
    response = client.post("/predict", json={**VALID_VISITOR, field: value})
    assert response.status_code == 422


def test_missing_field_is_rejected_with_422(client):
    body = {k: v for k, v in VALID_VISITOR.items() if k != "PageValues"}
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_field_is_rejected_with_422(client):
    assert client.post("/predict", json={**VALID_VISITOR, "Colour": "red"}).status_code == 422


def test_model_failure_returns_500_without_leaking_details(monkeypatch):
    with make_client(monkeypatch, BrokenModel()) as client:
        response = client.post("/predict", json=VALID_VISITOR)
    assert response.status_code == 500
    assert "exploded" not in response.text

def test_frontend_is_served(client):
    response = client.get("/app/")
    assert response.status_code == 200
    assert "Prédiction d'intention d'achat" in response.text
