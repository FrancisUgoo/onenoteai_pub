from fastapi import Depends, FastAPI

from app.routes import embeddings, generation, health, ocr
from app.security import require_api_key


app = FastAPI(
    title="Healtrics AI API",
    version="0.2.0",
)

# Public health endpoint
app.include_router(health.router)

# Protected AI endpoints
app.include_router(
    embeddings.router,
    dependencies=[Depends(require_api_key)],
)

app.include_router(
    generation.router,
    dependencies=[Depends(require_api_key)],
)

app.include_router(
    ocr.router,
    dependencies=[Depends(require_api_key)],
)