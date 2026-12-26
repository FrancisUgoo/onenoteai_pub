import httpx
from fastapi import HTTPException

from app.config import (
    EMBEDDING_URL,
    EMBEDDING_MODEL,
    VISION_URL,
    VISION_MODEL,
)


async def get_embedding(text: str) -> list[float]:
    """Generate an embedding using the local Qwen model."""

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text,
    }

    try:
        async with httpx.AsyncClient(timeout=540.0) as client:
            response = await client.post(
                f"{EMBEDDING_URL}/v1/embeddings",
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

        return result["data"][0]["embedding"]

    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail="Embedding model request failed",
        ) from exc


async def generate_text(content, max_tokens: int = 300) -> str:
    """Generate text or process images using Qwen3-VL."""

    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": content,
            }
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": False,
    }

    try:
        async with httpx.AsyncClient(timeout=540.0) as client:
            response = await client.post(
                f"{VISION_URL}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            result = response.json()

        return result["choices"][0]["message"]["content"]

    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail="Vision model request failed",
        ) from exc
