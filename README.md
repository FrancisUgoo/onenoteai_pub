# OneNoteAI
### Self-Hosted AI Inference Gateway on Microsoft Azure

**A self-hosted AI inference platform providing embedding generation, LLM text generation, and image-based OCR through a secured FastAPI gateway.**

OneNoteAI is an independently designed, developed, deployed, and maintained AI inference platform hosted on Microsoft Azure. It provides a centralized API through which applications can access locally hosted open-weight AI models without relying on external commercial inference APIs.

The project combines AI model serving, backend engineering, cloud infrastructure, identity-based security, automated deployment, and inference performance optimization.

**Live API:** [https://ai.healtricsapp.com](https://ai.healtricsapp.com)

**Source Code:** [GitHub Repository](https://github.com/FrancisUgoo/onenoteai)

The live gateway provides three primary inference endpoints: `/embed`, `/generate`, and `/ocr`. All three require a valid API key.

---

## 1. Project Overview

OneNoteAI provides three primary AI capabilities through a unified API:

- **Embedding generation:** Converts text into numerical vector representations for semantic search, similarity comparisons, and Retrieval-Augmented Generation (RAG).
- **LLM text generation:** Uses a locally hosted vision-language model for general-purpose text generation and AI-assisted processing.
- **Optical Character Recognition (OCR):** Extracts text from uploaded images, including handwritten documents, using multimodal AI inference.

Rather than sending inference requests to an external AI provider, OneNoteAI hosts its models on an Azure Virtual Machine using llama.cpp.

This provides greater control over model deployment, inference infrastructure, API security, and integration with applications such as Healtrics.

## 2. System Architecture

```text
                  CLIENT APPLICATIONS
                          |
                          v
                  HTTPS API REQUESTS
                          |
                          v
                 NGINX REVERSE PROXY
                 TLS / HTTPS / Rate Limit
                          |
                          v
                 FASTAPI APPLICATION
                    Port 8002
                          |
                 API KEY AUTHENTICATION
                          |
              +-----------+-----------+
              |                       |
              v                       v
       EMBEDDING ROUTE          GENERATION ROUTE
          /embed                  /generate
              |                       |
              v                       v
       LLAMA.CPP SERVER         LLAMA.CPP SERVER
          Port 8081               Port 8080
              |                       |
              v                       v
       Qwen3-Embedding-0.6B    Qwen3-VL-4B
              |
              v
       1024-DIMENSIONAL
        EMBEDDING VECTOR


                  OCR ROUTE
                     /ocr
                      |
                      v
                 FASTAPI
                      |
                      v
                Qwen3-VL-4B
                      |
                      v
                EXTRACTED TEXT


       SECURITY AND DEPLOYMENT INFRASTRUCTURE

       Azure Managed Identity
                |
                v
          Azure Key Vault
                |
                v
          API Secret Retrieval

       GitHub Actions
                |
                v
       Automated Testing
                |
                v
       Self-Hosted Azure Runner
                |
                v
       Release Deployment and Rollback
```

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI |
| AI inference | llama.cpp |
| Embedding model | Qwen3-Embedding-0.6B |
| Vision and generation model | Qwen3-VL-4B-Instruct |
| Model formats and quantization | GGUF, Q4_K_M, Q8_0 |
| Cloud infrastructure | Microsoft Azure Virtual Machine |
| Secret management | Azure Key Vault |
| Identity and access | Azure Managed Identity, Azure RBAC |
| Reverse proxy | Nginx |
| Transport security | HTTPS / TLS |
| Process management | Linux systemd |
| CI/CD | GitHub Actions |
| Testing | pytest |
| HTTP communication | HTTPX, Requests |
| Numerical processing | NumPy |
| Image processing | Pillow |

## 4. AI API Endpoints

OneNoteAI exposes three principal inference endpoints.

### A. POST `/embed`

Generates a numerical embedding from supplied text.

**Example request:**

```json
{
  "text": "Patient appointment scheduling and clinical records"
}
```

**Example response:**

```json
{
  "model": "Qwen3-Embedding-0.6B",
  "dimensions": 1024,
  "embedding": [0.012, -0.034, 0.056]
}
```

The example vector is abbreviated. The deployed configuration has been tested with 1,024-dimensional embeddings.

The endpoint uses the locally hosted Qwen embedding model through llama.cpp's embedding interface.

These embeddings can support semantic search, vector similarity comparisons, and RAG pipelines.

### B. POST `/generate`

Accepts a text prompt and generates a response using the locally hosted Qwen3-VL model.

**Example request:**

```json
{
  "prompt": "Explain the importance of secure healthcare information systems."
}
```

**Example response:**

```json
{
  "model": "Qwen3-VL-4B",
  "answer": "Generated response..."
}
```

The endpoint provides a reusable generation interface that can be integrated into different applications and AI workflows.

### C. POST `/ocr`

Accepts PNG, JPEG, and WebP image uploads and extracts visible text using Qwen3-VL.

OCR processing includes:

- Image upload validation.
- File-size validation (5 MiB maximum).
- Base64 image encoding.
- Multimodal prompt construction.
- Vision-language model inference.
- Extracted text returned to the client.

**Example response:**

```json
{
  "filename": "document.png",
  "model": "Qwen3-VL-4B",
  "extracted_text": "Transcribed document contents..."
}
```

The OCR implementation uses explicit transcription instructions to preserve visible text and line breaks while avoiding unsupported inference.

## 5. Reusable Python Client Functions

OneNoteAI provides reusable Python functions for consuming its live inference API.

The client allows Python applications and Jupyter notebooks to access the three deployed endpoints without needing to communicate directly with the underlying model servers.

**Live gateway:**

`https://ai.healtricsapp.com`

### Installation

Install the required packages:

```bash
pip install requests numpy
```

Pillow is additionally required if using the optional image optimization functionality.

### A. Configure the gateway and API authentication

```python
import os
from getpass import getpass
from pathlib import Path

import requests
import numpy as np

BASE_URL = "https://ai.healtricsapp.com"

API_KEY = (
    os.getenv("ONENOTEAI_API_KEY")
    or getpass("Enter OneNoteAI API key manually (hidden): ")
)

if not API_KEY:
    raise ValueError("An API key is required.")

SESSION = requests.Session()

# Attach the API key to every request.
SESSION.headers.update({"X-API-Key": API_KEY})

TIMEOUT = (10, 540)

print("Gateway configured:", BASE_URL)
```

The client retrieves the API key from the `ONENOTEAI_API_KEY` environment variable or requests it securely through hidden manual input.

The persistent Requests session automatically attaches the authentication header to subsequent requests.

The timeout specifies a maximum of 10 seconds to establish a connection and 540 seconds of inactivity while waiting for response data.

### B. Shared JSON request handler

The `_post_json()` helper is shared by the embedding and generation functions.

```python
def _post_json(path: str, payload: dict) -> dict:
    try:
        response = SESSION.post(
            f"{BASE_URL}{path}",
            json=payload,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.HTTPError as exc:
        status = exc.response.status_code
        detail = exc.response.text[:300]

        raise RuntimeError(
            f"{path}: HTTP {status}: {detail}"
        ) from None

    except requests.RequestException as exc:
        raise RuntimeError(
            f"{path}: network request failed: {exc}"
        ) from exc
```

This centralizes HTTP communication, authentication, timeout handling, and error reporting.

### C. Reusable embedding function

```python
def embed(text: str) -> np.ndarray:
    """Get a 1D float embedding vector for one text string."""

    result = _post_json("/embed", {"text": text})

    # Convert the response to a NumPy array.
    vector = np.asarray(
        result["embedding"],
        dtype=np.float32
    )

    # Validate the embedding shape.
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Unexpected embedding response shape")

    return vector
```

The function sends text to `/embed`, receives the numerical vector, and converts it into a NumPy array suitable for further numerical processing.

The deployed embedding model produces 1,024-dimensional vectors.

### D. Reusable text-generation function

```python
def generate(prompt: str) -> str:
    """Generate text using the OneNoteAI vision/language model."""

    result = _post_json("/generate", {"prompt": prompt})

    return result["answer"]
```

This function sends a prompt to `/generate` and returns the generated answer.

### E. Reusable OCR function

```python
def ocr(image_path: str | Path) -> str:
    """Upload PNG/JPEG/WEBP and return extracted text."""

    image_path = Path(image_path)

    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(image_path.suffix.lower())

    if not mime:
        raise ValueError("Use a PNG, JPEG, or WEBP image")

    if image_path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("Image exceeds the API's 5 MiB limit")

    with image_path.open("rb") as handle:
        response = SESSION.post(
            f"{BASE_URL}/ocr",
            files={
                "file": (image_path.name, handle, mime)
            },
            timeout=TIMEOUT,
        )

    if not response.ok:
        raise RuntimeError(
            f"/ocr: HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )

    return response.json()["extracted_text"]
```

The OCR function validates the image format and file size before uploading it to the live inference gateway.

It returns the extracted text rather than the complete API response.

### F. Example usage

```python
# Generate an embedding
vector = embed(
    "Healthcare information retrieval"
)

print("Embedding dimensions:", vector.shape)

# Generate text
answer = generate(
    "Explain how semantic search works."
)

print(answer)

# Extract text from a handwritten document
text = ocr("handwritten-note.png")

print(text)
```

**Important:** All three functions require a valid OneNoteAI API key. The client does not contain a hardcoded credential.

The functions provide a reusable way for other Python applications to consume the deployed inference infrastructure.

## 6. Cloud Infrastructure and Deployment

OneNoteAI runs on a Microsoft Azure Linux Virtual Machine.

The application is separated into independently managed services:

- FastAPI backend.
- Embedding inference server.
- Vision-language inference server.

Each model server runs as a systemd service and communicates with FastAPI through localhost.

This keeps the model inference services separate from the public API gateway.

### Nginx and HTTPS

Nginx provides the public-facing reverse proxy.

Its responsibilities include:

- Receiving HTTPS requests.
- TLS termination.
- Forwarding requests to FastAPI.
- HTTP-to-HTTPS redirection.
- Request rate limiting.
- Request-size restrictions.

The model inference ports are bound to localhost rather than exposed directly to the public internet.

### Automated Deployment with GitHub Actions

OneNoteAI uses a GitHub Actions CI/CD workflow.

The deployment process follows this sequence:

1. A change is pushed to the main branch.
2. GitHub Actions checks out the repository.
3. Python dependencies are installed.
4. Backend and deployment tests execute.
5. The exact tested Git commit is packaged into a release archive.
6. The release artifact is transferred to a dedicated self-hosted Azure runner.
7. The deployment script prepares a new application release.
8. The application environment is created and dependencies installed.
9. The new release is activated.
10. FastAPI is restarted and health-checked.
11. The previously healthy release is restored if deployment fails.

The deployment architecture uses release directories and controlled activation rather than simply overwriting the currently running application.

This provides a safer deployment and recovery mechanism.

## 7. Security Architecture

Security was incorporated into the application and infrastructure rather than treated as an afterthought.

### Azure Key Vault

The API authentication secret is stored in Azure Key Vault rather than committed to the source repository.

The application retrieves the secret using:

- Azure system-assigned Managed Identity.
- Azure RBAC.
- `ManagedIdentityCredential`.
- Azure Key Vault `SecretClient`.

The application caches the retrieved secret in memory to avoid unnecessary Key Vault requests.

### API Key Authentication

Protected API endpoints require the `X-API-Key` HTTP header.

FastAPI validates incoming credentials against the expected API key using Python's `hmac.compare_digest()`.

Missing or invalid credentials are rejected.

### Additional Security Measures

- Model servers restricted to localhost.
- Nginx HTTPS termination.
- Request rate limiting.
- File upload validation.
- Environment-based configuration.
- Restricted SSH deployment entry point.
- Controlled production deployment.
- Automated application tests.

## 8. Performance Optimization

Performance optimization became an important part of the project, particularly for handwritten document OCR.

Initial tests showed that CPU-based vision inference could take several minutes for complex handwritten images.

Rather than immediately increasing Azure infrastructure costs, I investigated the actual inference timings reported by llama.cpp.

### Image Resolution Optimization

A reusable Python image-processing function was introduced in the Jupyter client to resize images before uploading them to the OCR endpoint.

It preserves aspect ratio and avoids modifying the original image.

One handwritten-image experiment produced these results:

| Maximum image dimension | OCR time |
|---|---:|
| 1,400 pixels | 174.14 seconds |
| 1,000 pixels | 108.08 seconds |
| 800 pixels | 87.57 seconds |

The 800-pixel result was approximately 49.7% faster than the 1,400-pixel result in that experiment.

However, image resolution must be balanced against transcription accuracy, especially for small handwriting and numerical clinical information.

### Model Inference Analysis

I investigated llama.cpp inference logs to distinguish:

- Prompt evaluation time.
- Prompt token counts.
- Generated token counts.
- Token-generation speed.
- Total inference time.

Repeated image submissions sometimes benefited from prompt-cache reuse, significantly reducing prompt evaluation time.

### CPU Thread Benchmarking

The vision model was tested with different generation thread configurations:

| Generation threads | Observed generation speed |
|---|---:|
| 2 | Approximately 5.1 tokens/sec |
| 3 | Approximately 7.7 tokens/sec |
| 4 | Approximately 8.5 tokens/sec |

The four-thread configuration provided the best observed decoding performance in these experiments and was retained as the baseline.

These are representative measurements from individual tests, not controlled performance guarantees.

## 9. Testing and Reliability

The project includes automated tests covering:

- API endpoint behavior.
- Request validation.
- API key authentication.
- Key Vault integration.
- Missing and invalid authentication.
- Deployment installation.
- Release management.
- Deployment recovery.
- Service configuration.

The GitHub Actions workflow runs the backend and deployment test suites before permitting production deployment.

Health checks are also performed after deployment to verify that the expected application release is running.

## 10. Integration with Healtrics

OneNoteAI was developed as a reusable inference infrastructure component for the broader Healtrics healthcare technology project.

Its capabilities provide a foundation for:

- Document embedding and semantic retrieval.
- Clinical and operational document OCR.
- LLM-based text generation.
- Retrieval-Augmented Generation pipelines.
- Processing handwritten forms and scanned documents.
- Future integration with healthcare information systems.

The separation between the inference gateway and consuming applications allows different projects to reuse the same AI infrastructure.

## 11. Future Improvements

Potential next development areas include:

- GPU-accelerated inference.
- Higher-throughput concurrent inference.
- Asynchronous document-processing jobs and queues.
- Improved OCR accuracy evaluation.
- Adaptive image preprocessing.
- Structured JSON generation and validation.
- Monitoring and inference performance dashboards.
- Production scaling and workload management.

These are future enhancements, not claims about currently implemented features.

## 12. Key Engineering Experience Demonstrated

OneNoteAI demonstrates practical experience across several engineering disciplines:

- Designing and deploying self-hosted AI inference infrastructure.
- Integrating open-weight embedding and vision-language models.
- Building REST APIs with FastAPI.
- Developing reusable Python clients for remote AI inference.
- Managing cloud infrastructure on Microsoft Azure.
- Implementing identity-based secret retrieval and API authentication.
- Configuring Linux systemd services.
- Securing public application access through Nginx and HTTPS.
- Building automated CI/CD workflows.
- Implementing release management and rollback.
- Measuring and optimizing CPU-based model inference.

---

## Project Information

**Project:** OneNoteAI — Self-Hosted AI Inference Gateway

**Developer:** Independent personal engineering project

**Live API:** [https://ai.healtricsapp.com](https://ai.healtricsapp.com)

**GitHub Repository:** [https://github.com/FrancisUgoo/onenoteai](https://github.com/FrancisUgoo/onenoteai)

**Status:** Deployed and operational; ongoing optimization and development.

*Model weights are not included in this repository. Users must obtain compatible model files separately and comply with their respective licensing terms.*

---

**Built to provide reusable, self-hosted AI inference capabilities for applications, research workflows, and future healthcare technology solutions.**
