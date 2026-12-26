import os

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Healtrics AI API",
    version="0.1.0"
)

EMBEDDING_URL = os.getenv(
    "EMBEDDING_URL",
    "http://127.0.0.1:8081"
)


class EmbedRequest(BaseModel):
    text: str = Field(min_length=1)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "Healtrics AI API"
    }


@app.post("/embed")
async def embed(request: EmbedRequest):
    payload = {
        "model": "Qwen3-Embedding-0.6B",
        "input": request.text
    }

    try:
        async with httpx.AsyncClient(timeout=540.0) as client:
            response = await client.post(
                f"{EMBEDDING_URL}/v1/embeddings",
                json=payload
            )
            response.raise_for_status()
            result = response.json()

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Embedding model service unavailable"
        ) from exc

    vector = result["data"][0]["embedding"]

    return {
        "model": result.get("model"),
        "dimensions": len(vector),
        "embedding": vector
    }

# ------------------------------------------
# Qwen3-VL: Text generation and image OCR
# ------------------------------------------

import base64
from fastapi import File, UploadFile

VISION_URL = os.getenv(
    "VISION_URL",
    "http://127.0.0.1:8080"
)

VISION_MODEL = os.getenv(
    "VISION_MODEL",
    "Qwen3-VL-4B"
)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)


async def call_vision_model(content, max_tokens=300):
    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(timeout=540.0) as client:
            response = await client.post(
                f"{VISION_URL}/v1/chat/completions",
                json=payload
            )
            response.raise_for_status()
            result = response.json()

        return result["choices"][0]["message"]["content"]

    except (httpx.HTTPError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail="Vision model request failed"
        ) from exc


@app.post("/generate")
async def generate(request: GenerateRequest):
    answer = await call_vision_model(request.prompt)

    return {
        "model": VISION_MODEL,
        "answer": answer
    }


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    allowed_types = {
        "image/png",
        "image/jpeg",
        "image/webp"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only PNG, JPEG, and WebP images are supported"
        )

    max_bytes = 5 * 1024 * 1024
    image_bytes = await file.read(max_bytes + 1)

    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 5 MiB limit"
        )

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Image is empty"
        )

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    content = [
        {
            "type": "text",
            "text": (
                "Transcribe all visible text exactly. "
                "Preserve line breaks. "
                "Do not infer missing information."
            )
        },
        {
            "type": "image_url",
            "image_url": {
                "url": (
                    f"data:{file.content_type};base64,"
                    f"{encoded_image}"
                )
            }
        }
    ]

    extracted_text = await call_vision_model(
        content,
        max_tokens=1000
    )

    return {
        "filename": file.filename,
        "model": VISION_MODEL,
        "extracted_text": extracted_text
    }
