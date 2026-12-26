from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    text: str = Field(min_length=1)


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embedding: list[float]


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)


class GenerateResponse(BaseModel):
    model: str
    answer: str


class OCRResponse(BaseModel):
    filename: str
    model: str
    extracted_text: str