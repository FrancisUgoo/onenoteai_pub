from fastapi import APIRouter

from app.config import EMBEDDING_MODEL
from app.model_client import get_embedding
from app.schemas import EmbedRequest, EmbedResponse

router = APIRouter()


@router.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    vector = await get_embedding(request.text)

    return {
        "model": EMBEDDING_MODEL,
        "dimensions": len(vector),
        "embedding": vector
    }