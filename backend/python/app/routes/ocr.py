import base64

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import VISION_MODEL
from app.model_client import generate_text
from app.schemas import OCRResponse

router = APIRouter()

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@router.post("/ocr", response_model=OCRResponse)
async def ocr(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only PNG, JPEG, and WebP images are supported"
        )

    image_bytes = await file.read(MAX_IMAGE_BYTES + 1)

    if len(image_bytes) > MAX_IMAGE_BYTES:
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

    extracted_text = await generate_text(
        content,
        max_tokens=3000
    )

    return {
        "filename": file.filename,
        "model": VISION_MODEL,
        "extracted_text": extracted_text
    }