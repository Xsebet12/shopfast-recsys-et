"""Pruebas funcionales, de integración y seguridad (TC-01 a TC-10) para FastAPI."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.event_queue import EventPublisher
from src.model.generate_dataset import generate_dataset
from src.model.recommender import RecommenderService
from src.model.train import train_model


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("shopfast_api_model")
    dataset_path = root / "interactions.csv"
    model_path = root / "model.pkl"
    generate_dataset(output_path=dataset_path, seed=42)
    train_model(dataset_path=dataset_path, model_path=model_path)
    return model_path


@pytest.fixture
def client(monkeypatch, trained_model_path):
    monkeypatch.setenv("API_KEY", "shopfast-test-key")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "100")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    main._recommender = RecommenderService(model_path=trained_model_path)
    main._event_publisher = EventPublisher(mode_override="memory")
    main._request_times.clear()
    return TestClient(main.app)


def test_tc01_health_public_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_tc02_recommendations_require_api_key(client):
    response = client.get("/recommendations/U-001")
    assert response.status_code == 401


def test_tc03_recommendations_reject_invalid_api_key(client):
    response = client.get(
        "/recommendations/U-001",
        headers={"x-api-key": "clave-invalida"},
    )
    assert response.status_code == 401


def test_tc04_recommendations_return_sorted_top_10_for_valid_user(client):
    response = client.get(
        "/recommendations/U-300",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert response.status_code == 200
    items = response.json()["recommendations"]
    assert len(items) == 10
    scores = [item["predicted_score"] for item in items]
    assert scores == sorted(scores, reverse=True)
    assert all("reason" in item and "price" in item for item in items)


def test_tc05_cold_start_user_falls_back_to_top_sellers(client):
    response = client.get(
        "/recommendations/U-99999",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert response.status_code == 200
    items = response.json()["recommendations"]
    assert len(items) == 10
    assert all("más vendidos" in item["reason"] for item in items)


def test_tc06_recommendations_respect_custom_limit(client):
    response = client.get(
        "/recommendations/U-001?limit=5",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert response.status_code == 200
    items = response.json()["recommendations"]
    assert len(items) == 5


def test_tc07_track_interaction_accepts_valid_purchase(client):
    response = client.post(
        "/track-interaction",
        headers={"x-api-key": "shopfast-test-key"},
        json={
            "user_id": "U-001",
            "product_id": "P-051",
            "interaction_type": "compra",
            "rating": 5,
        },
    )
    assert response.status_code == 202
    assert response.json()["status"] == "accepted"


def test_tc08_track_interaction_rejects_invalid_payload(client):
    response = client.post(
        "/track-interaction",
        headers={"x-api-key": "shopfast-test-key"},
        json={"user_id": "U-001", "interaction_type": "clic"},
    )
    assert response.status_code == 422


def test_tc09_rate_limiter_blocks_over_100_requests_per_minute(client):
    statuses = []
    for _ in range(105):
        resp = client.get(
            "/recommendations/U-001?limit=1",
            headers={
                "x-api-key": "shopfast-test-key",
                "x-forwarded-for": "203.0.113.10",
            },
        )
        statuses.append(resp.status_code)
    assert 429 in statuses
    assert statuses[100] == 429


def test_tc10_related_products_cache_and_metrics_endpoint(client):
    first = client.get(
        "/recommendations/U-001",
        headers={"x-api-key": "shopfast-test-key"},
    )
    second = client.get(
        "/recommendations/U-001",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.headers.get("x-cache-hit") == "true"

    anchor_id = first.json()["recommendations"][0]["product_id"]
    related_resp = client.get(
        f"/recommendations/U-001/related/{anchor_id}?limit=5",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert related_resp.status_code == 200
    related = related_resp.json()["recommendations"]
    assert len(related) == 5
    assert all(item["product_id"] != anchor_id for item in related)

    metrics_resp = client.get(
        "/metrics",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert metrics_resp.status_code == 200
    assert "telemetry" in metrics_resp.json()


def test_track_interaction_requires_rating_for_rating_event(client):
    response = client.post(
        "/track-interaction",
        headers={"x-api-key": "shopfast-test-key"},
        json={
            "user_id": "U-001",
            "product_id": "P-051",
            "interaction_type": "rating",
        },
    )
    assert response.status_code == 422


def test_internal_run_tests_endpoint_passes_all_ten(client):
    response = client.post(
        "/internal/run-tests",
        headers={"x-api-key": "shopfast-test-key"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 10
    assert body["passed"] == 10
