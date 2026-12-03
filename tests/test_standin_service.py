import pytest
from fastapi.testclient import TestClient

import app.standin_service as service


@pytest.fixture
def client(monkeypatch):
    service.request_times.clear()
    service.daily_request_times.clear()
    service.active_requests = 0

    monkeypatch.setattr(service, "BASE_DELAY", 0)
    monkeypatch.setattr(service, "MAX_RPM", 30)
    monkeypatch.setattr(service, "MAX_RPD", 1000)
    monkeypatch.setattr(service, "MAX_CONCURRENT", 5)
    monkeypatch.setattr(service, "FAILURE_RATE", 0)
    monkeypatch.setattr(service, "SLOWDOWN_AFTER", 3)

    with TestClient(service.app) as test_client:
        yield test_client

    service.request_times.clear()
    service.daily_request_times.clear()
    service.active_requests = 0


def payload(stream=False):
    return {
        "model": "standin-model",
        "messages": [
            {"role": "user", "content": "Explain machine learning"}
        ],
        "stream": stream
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_metrics_endpoint(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.json()["max_rpm"] == 30
    assert response.json()["max_concurrent"] == 5


def test_normal_chat_response(client):
    response = client.post(
        "/v1/chat/completions",
        json=payload()
    )

    assert response.status_code == 200
    assert "simulated stand-in model response" in (
        response.json()["choices"][0]["message"]["content"]
    )
    assert service.active_requests == 0


def test_streaming_response(client):
    response = client.post(
        "/v1/chat/completions",
        json=payload(stream=True)
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "data: [DONE]" in response.text
    assert service.active_requests == 0


def test_daily_request_limit(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_RPD", 1)

    first = client.post("/v1/chat/completions", json=payload())
    second = client.post("/v1/chat/completions", json=payload())

    assert first.status_code == 200
    assert second.status_code == 429


def test_per_minute_request_limit(client, monkeypatch):
    monkeypatch.setattr(service, "MAX_RPM", 1)

    first = client.post("/v1/chat/completions", json=payload())
    second = client.post("/v1/chat/completions", json=payload())

    assert first.status_code == 200
    assert second.status_code == 429


def test_simulated_server_failure(client, monkeypatch):
    monkeypatch.setattr(service, "FAILURE_RATE", 1.0)
    monkeypatch.setattr(service.random, "random", lambda: 0.0)

    response = client.post("/v1/chat/completions", json=payload())

    assert response.status_code == 503
    assert service.active_requests == 0
