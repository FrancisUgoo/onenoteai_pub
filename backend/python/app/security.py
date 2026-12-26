import hmac
import os
from functools import lru_cache

from azure.identity import ManagedIdentityCredential
from azure.keyvault.secrets import SecretClient
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


@lru_cache(maxsize=1)
def get_expected_api_key() -> str:
    provider = os.getenv(
        "ONENOTEAI_SECRET_PROVIDER", "environment"
    ).strip().lower()

    if provider == "azure_keyvault":
        vault_url = os.getenv("ONENOTEAI_KEY_VAULT_URL")

        if not vault_url:
            raise RuntimeError(
                "ONENOTEAI_KEY_VAULT_URL is required"
            )

        credential = ManagedIdentityCredential()

        client = SecretClient(
            vault_url=vault_url,
            credential=credential,
        )

        key = client.get_secret("onenoteai-api-key").value

    elif provider == "environment":
        key = os.getenv("ONENOTEAI_API_KEY")

    else:
        raise RuntimeError(
            f"Unsupported secret provider: {provider}"
        )

    if not key:
        raise RuntimeError(
            "API authentication is not configured"
        )

    return key


async def require_api_key(
    provided_key: str | None = Security(api_key_header),
):
    try:
        expected_key = get_expected_api_key()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is unavailable",
        ) from None

    if not provided_key or not hmac.compare_digest(
        provided_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
