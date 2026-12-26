from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.security import get_expected_api_key

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_configuration(monkeypatch):
    monkeypatch.delenv(
        "ONENOTEAI_SECRET_PROVIDER", raising=False
    )
    monkeypatch.delenv(
        "ONENOTEAI_KEY_VAULT_URL", raising=False
    )
    monkeypatch.delenv(
        "ONENOTEAI_API_KEY", raising=False
    )

    get_expected_api_key.cache_clear()

    yield

    get_expected_api_key.cache_clear()


def configure_keyvault(monkeypatch):
    monkeypatch.setenv(
        "ONENOTEAI_SECRET_PROVIDER",
        "azure_keyvault",
    )
    monkeypatch.setenv(
        "ONENOTEAI_KEY_VAULT_URL",
        "https://example.vault.azure.net/",
    )


def mock_keyvault(monkeypatch, value="vault-secret"):
    fake_client = MagicMock()
    fake_client.get_secret.return_value = SimpleNamespace(
        value=value
    )

    credential_mock = MagicMock()
    client_mock = MagicMock(return_value=fake_client)

    monkeypatch.setattr(
        "app.security.ManagedIdentityCredential",
        credential_mock,
    )
    monkeypatch.setattr(
        "app.security.SecretClient",
        client_mock,
    )

    return fake_client, credential_mock, client_mock


def test_keyvault_retrieves_secret(monkeypatch):
    configure_keyvault(monkeypatch)

    fake_client, credential_mock, client_mock = (
        mock_keyvault(monkeypatch)
    )

    assert get_expected_api_key() == "vault-secret"

    credential_mock.assert_called_once_with()

    client_mock.assert_called_once_with(
        vault_url="https://example.vault.azure.net/",
        credential=credential_mock.return_value,
    )

    fake_client.get_secret.assert_called_once_with(
        "onenoteai-api-key"
    )


def test_keyvault_authenticated_request(monkeypatch):
    configure_keyvault(monkeypatch)

    fake_client, _, _ = mock_keyvault(monkeypatch)

    async def fake_get_embedding(text):
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(
        "app.routes.embeddings.get_embedding",
        fake_get_embedding,
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "vault-secret"},
        json={"text": "Hello"},
    )

    assert response.status_code == 200
    assert response.json()["embedding"] == [
        0.1, 0.2, 0.3
    ]

    fake_client.get_secret.assert_called_once_with(
        "onenoteai-api-key"
    )


def test_keyvault_rejects_invalid_key(monkeypatch):
    configure_keyvault(monkeypatch)
    mock_keyvault(monkeypatch)

    response = client.post(
        "/embed",
        headers={"X-API-Key": "wrong-secret"},
        json={"text": "Hello"},
    )

    assert response.status_code == 401


def test_keyvault_missing_url_fails_closed(monkeypatch):
    monkeypatch.setenv(
        "ONENOTEAI_SECRET_PROVIDER",
        "azure_keyvault",
    )
    monkeypatch.setenv(
        "ONENOTEAI_API_KEY",
        "local-secret",
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "local-secret"},
        json={"text": "Hello"},
    )

    assert response.status_code == 503


def test_keyvault_failure_fails_closed(monkeypatch):
    configure_keyvault(monkeypatch)

    fake_client, _, _ = mock_keyvault(monkeypatch)

    fake_client.get_secret.side_effect = RuntimeError(
        "Key Vault unavailable"
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "anything"},
        json={"text": "Hello"},
    )

    assert response.status_code == 503


def test_keyvault_empty_secret_fails_closed(monkeypatch):
    configure_keyvault(monkeypatch)
    mock_keyvault(monkeypatch, value="")

    response = client.post(
        "/embed",
        headers={"X-API-Key": "anything"},
        json={"text": "Hello"},
    )

    assert response.status_code == 503


def test_unsupported_provider_fails_closed(monkeypatch):
    monkeypatch.setenv(
        "ONENOTEAI_SECRET_PROVIDER",
        "unsupported_provider",
    )
    monkeypatch.setenv(
        "ONENOTEAI_API_KEY",
        "local-secret",
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "local-secret"},
        json={"text": "Hello"},
    )

    assert response.status_code == 503


def test_environment_provider_still_works(monkeypatch):
    monkeypatch.setenv(
        "ONENOTEAI_SECRET_PROVIDER",
        "environment",
    )
    monkeypatch.setenv(
        "ONENOTEAI_API_KEY",
        "university-secret",
    )

    async def fake_get_embedding(text):
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(
        "app.routes.embeddings.get_embedding",
        fake_get_embedding,
    )

    response = client.post(
        "/embed",
        headers={"X-API-Key": "university-secret"},
        json={"text": "Hello"},
    )

    assert response.status_code == 200