import os

from fastapi.testclient import TestClient

from app.main import app

import pytest
from app.security import get_expected_api_key


client = TestClient(app)

@pytest.fixture(autouse=True)
def reset_api_key_cache(monkeypatch):
    monkeypatch.delenv("ONENOTEAI_KEY_VAULT_URL", raising=False)
    get_expected_api_key.cache_clear()

    yield

    get_expected_api_key.cache_clear()


def test_health_remains_public():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_embedding_requires_api_key(monkeypatch):
    monkeypatch.setenv("ONENOTEAI_API_KEY", "test-secret")

    response = client.post(
        "/embed",
        json={"text": "Hello"}
    )

    assert response.status_code == 401


def test_generation_requires_api_key(monkeypatch):
    monkeypatch.setenv("ONENOTEAI_API_KEY", "test-secret")

    response = client.post(
        "/generate",
        json={"prompt": "Hello"}
    )

    assert response.status_code == 401


def test_ocr_requires_api_key(monkeypatch):
    monkeypatch.setenv("ONENOTEAI_API_KEY", "test-secret")

    response = client.post("/ocr")

    assert response.status_code == 401


def test_invalid_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("ONENOTEAI_API_KEY", "correct-secret")

    response = client.post(
        "/embed",
        headers={"X-API-Key": "wrong-secret"},
        json={"text": "Hello"}
    )

    assert response.status_code == 401


def test_unconfigured_authentication_fails_closed(monkeypatch):
    monkeypatch.delenv("ONENOTEAI_API_KEY", raising=False)

    response = client.post(
        "/embed",
        headers={"X-API-Key": "anything"},
        json={"text": "Hello"}
    )

    assert response.status_code == 503


def test_valid_api_key_allows_embedding(monkeypatch):
    monkeypatch.setenv("ONENOTEAI_API_KEY", "test-secret")

    async def fake_get_embedding(text):
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(
        "app.routes.embeddings.get_embedding",
        fake_get_embedding,
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "test-secret"},
        json={"text": "Hello"}
    )

    assert response.status_code == 200
    assert response.json()["embedding"] == [0.1, 0.2, 0.3]
    assert response.json()["dimensions"] == 3