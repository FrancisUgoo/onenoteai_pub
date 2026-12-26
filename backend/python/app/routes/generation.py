from fastapi import APIRouter

from app.config import VISION_MODEL
from app.model_client import generate_text
from app.schemas import GenerateRequest, GenerateResponse

router = APIRouter()


@router.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    answer = await generate_text(request.prompt)

    return {
        "model": VISION_MODEL,
        "answer": answer
    }