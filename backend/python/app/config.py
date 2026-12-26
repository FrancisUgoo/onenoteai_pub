import os

EMBEDDING_URL = os.getenv(
    "EMBEDDING_URL",
    "http://127.0.0.1:8081"
)

VISION_URL = os.getenv(
    "VISION_URL",
    "http://127.0.0.1:8080"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "Qwen3-Embedding-0.6B"
)

VISION_MODEL = os.getenv(
    "VISION_MODEL",
    "Qwen3-VL-4B"
)