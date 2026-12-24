from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

VALID = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


@pytest.fixture(scope="module")
def client(trained_pipeline):
    """Подставляем обученный пайплайн из фикстуры: тесты не зависят от models/ на диске."""
    from src.service import app as app_module

    app_module.holder.model = trained_pipeline
    app_module.holder.version = "test:fixture"
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test:fixture"


def test_version_endpoint(client):
    resp = client.get("/version")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service_version"] == "1.1.0"
    assert body["model_version"] == "test:fixture"
    assert "git_sha" in body["details"]


def test_predict_returns_valid_probability(client):
    resp = client.post("/predict", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] in (0, 1)
    assert body["model_version"] == "test:fixture"


def test_predict_missing_field_returns_422(client):
    payload = dict(VALID)
    del payload["tenure_months"]
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_out_of_range_returns_422(client):
    assert client.post("/predict", json=dict(VALID, tenure_months=-5)).status_code == 422


def test_predict_unknown_category_returns_422(client):
    assert client.post("/predict", json=dict(VALID, contract_type="lifetime")).status_code == 422


def test_predict_batch_returns_all_predictions(client):
    resp = client.post("/predict/batch", json={"items": [VALID, dict(VALID, tenure_months=60)]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert all(0.0 <= p["churn_probability"] <= 1.0 for p in body["predictions"])


def test_predict_batch_empty_returns_422(client):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_predict_returns_503_when_model_not_loaded(client, monkeypatch):
    from src.service import app as app_module

    monkeypatch.setattr(app_module.holder, "model", None)
    monkeypatch.setattr(app_module.holder, "version", "not-loaded")
    assert client.post("/predict", json=VALID).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_explain_returns_top_5_features(client):
    resp = client.post("/explain", json=VALID)
    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] == "linear_contribution"
    assert len(body["top_features"]) == 5
    contribs = [abs(item["contribution"]) for item in body["top_features"]]
    assert contribs == sorted(contribs, reverse=True)


def test_request_id_header_generated_and_propagated(client):
    r_auto = client.get("/health")
    assert r_auto.headers.get("X-Request-ID")

    custom_id = "trace-mlops-123"
    r_custom = client.get("/health", headers={"X-Request-ID": custom_id})
    assert r_custom.headers.get("X-Request-ID") == custom_id


def test_reload_endpoint(client, monkeypatch):
    from src.service import app as app_module

    def fake_load():
        app_module.holder.version = "test:reloaded"

    monkeypatch.setattr(app_module.holder, "load", fake_load)
    resp = client.post("/reload")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model_version": "test:reloaded"}
    app_module.holder.version = "test:fixture"


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    client.post("/predict", json=VALID)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "prediction_requests_total" in text
    assert "prediction_latency_seconds" in text
    assert "prediction_probability" in text
    assert "model_loaded 1.0" in text
