from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


import pytest

@pytest.fixture(autouse=True)
def authenticated_api_client(monkeypatch):
    """Authenticate requests in the existing API behavior tests."""
    test_key = "test-api-key-for-unit-tests"

    monkeypatch.setenv("ONENOTEAI_API_KEY", test_key)
    monkeypatch.setattr(
        client,
        "headers",
        {**client.headers, "X-API-Key": test_key},
    )


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_embed():
    fake_vector = [0.1] * 1024

    with patch(
        "app.routes.embeddings.get_embedding",
        new_callable=AsyncMock,
        return_value=fake_vector,
    ):
        response = client.post(
            "/embed",
            json={"text": "The patient has hypertension."},
        )

    assert response.status_code == 200
    assert response.json()["dimensions"] == 1024
    assert len(response.json()["embedding"]) == 1024


def test_embed_rejects_empty_text():
    response = client.post(
        "/embed",
        json={"text": ""},
    )

    assert response.status_code == 422


def test_generate():
    with patch(
        "app.routes.generation.generate_text",
        new_callable=AsyncMock,
        return_value="RAG retrieves evidence before generating answers.",
    ):
        response = client.post(
            "/generate",
            json={"prompt": "Explain RAG."},
        )

    assert response.status_code == 200
    assert "RAG retrieves evidence" in response.json()["answer"]


def test_ocr():
    with patch(
        "app.routes.ocr.generate_text",
        new_callable=AsyncMock,
        return_value="Patient: Jane Doe",
    ):
        response = client.post(
            "/ocr",
            files={
                "file": (
                    "test.png",
                    b"\x89PNG\r\n\x1a\n",
                    "image/png",
                )
            },
        )

    assert response.status_code == 200
    assert response.json()["extracted_text"] == "Patient: Jane Doe"


def test_ocr_rejects_unsupported_file():
    response = client.post(
        "/ocr",
        files={
            "file": (
                "notes.txt",
                b"Hello",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400