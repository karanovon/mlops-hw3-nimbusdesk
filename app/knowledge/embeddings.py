import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    dimensions: Literal[1536]
    input_version: Literal["title-body-v1"]
    timeout_seconds: float = Field(gt=0, le=60)
    max_batch_size: int = Field(gt=0, le=32)
    max_text_bytes: int = Field(gt=0, le=8000)
    max_batch_bytes: int = Field(gt=0, le=32000)


class EmbeddingError(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    input_tokens: int
    model: str
    duration_ms: float
    request_id: str | None


def load_settings():
    path = ROOT / "configs/embeddings.json"
    return EmbeddingSettings.model_validate_json(
        path.read_text(encoding="utf-8")
    )


def embed_texts(texts, *, client=None, api_key=None):
    settings = load_settings()

    if not isinstance(texts, list) or not 1 <= len(texts) <= settings.max_batch_size:
        raise ValueError("Invalid embedding batch size")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Embedding inputs must be nonempty strings")

    sizes = [len(text.encode("utf-8")) for text in texts]
    if max(sizes) > settings.max_text_bytes:
        raise ValueError("Embedding input exceeds byte limit")
    if sum(sizes) > settings.max_batch_bytes:
        raise ValueError("Embedding batch exceeds byte limit")

    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    if not key.strip():
        raise EmbeddingError("OPENAI_API_KEY is empty")

    started = perf_counter()
    context = nullcontext(client) if client is not None else httpx.Client()

    try:
        with context as active:
            response = active.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {key.strip()}"},
                json={
                    "model": settings.model,
                    "input": texts,
                    "dimensions": settings.dimensions,
                    "encoding_format": "float",
                },
                timeout=settings.timeout_seconds,
            )
    except httpx.TimeoutException:
        raise EmbeddingError("Embedding request timed out") from None
    except httpx.RequestError:
        raise EmbeddingError("Embedding network error") from None

    if response.status_code != 200:
        raise EmbeddingError(f"Embedding provider HTTP {response.status_code}")

    try:
        body = response.json()
        items = body["data"]
        if not isinstance(items, list) or len(items) != len(texts):
            raise ValueError("Invalid result count")
        indices = [item["index"] for item in items]
        if (
            any(type(index) is not int for index in indices)
            or sorted(indices) != list(range(len(texts)))
        ):
            raise ValueError("Invalid result indices")

        vectors = []
        for item in sorted(items, key=lambda item: item["index"]):
            raw = item["embedding"]
            if not isinstance(raw, list) or len(raw) != settings.dimensions:
                raise ValueError("Invalid vector dimensions")
            if any(type(value) not in (int, float) for value in raw):
                raise ValueError("Invalid vector values")
            vector = [float(value) for value in raw]
            if not all(math.isfinite(value) for value in vector) or not any(vector):
                raise ValueError("Nonfinite or zero vector")
            vectors.append(vector)

        tokens = body["usage"]["prompt_tokens"]
        if type(tokens) is not int or tokens < 0:
            raise ValueError("Invalid token usage")
        if body["model"] != settings.model:
            raise ValueError("Unexpected embedding model")
    except (KeyError, TypeError, ValueError, OverflowError):
        raise EmbeddingError("Invalid embedding provider response") from None

    return EmbeddingBatch(
        vectors=vectors,
        input_tokens=tokens,
        model=body["model"],
        duration_ms=(perf_counter() - started) * 1000,
        request_id=response.headers.get("x-request-id"),
    )
