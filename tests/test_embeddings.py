import json

import httpx
import pytest

from app.knowledge.embeddings import EmbeddingError, embed_texts


def vector(index=0):
    values = [0.0] * 1536
    values[index] = 1.0
    return values


def test_embedding_response_is_reordered_and_usage_preserved():
    def handler(request):
        payload = json.loads(request.content)
        assert payload["input"] == ["Первый", "Второй"]
        assert payload["dimensions"] == 1536
        return httpx.Response(
            200,
            headers={"x-request-id": "test-request"},
            json={
                "model": "text-embedding-3-small",
                "usage": {"prompt_tokens": 10},
                "data": [
                    {"index": 1, "embedding": vector(1)},
                    {"index": 0, "embedding": vector(0)},
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = embed_texts(
            ["Первый", "Второй"], client=client, api_key="test-only-key"
        )

    assert result.vectors == [vector(0), vector(1)]
    assert result.input_tokens == 10
    assert result.request_id == "test-request"
    assert result.duration_ms >= 0


@pytest.mark.parametrize("status", [401, 429, 500])
def test_provider_errors_are_controlled(status):
    def handler(request):
        return httpx.Response(status, json={"error": "test error"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(EmbeddingError, match=f"HTTP {status}"):
            embed_texts(["Текст"], client=client, api_key="test-only-key")


@pytest.mark.parametrize("texts", [
    [],
    [""],
    ["a" * 8001],
    ["Текст"] * 33,
])
def test_invalid_inputs_are_rejected_before_network(texts):
    def handler(request):
        pytest.fail("Invalid input must not reach provider")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError):
            embed_texts(texts, client=client, api_key="test-only-key")


def test_wrong_vector_dimensions_are_rejected():
    def handler(request):
        return httpx.Response(200, json={
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 1},
            "data": [{"index": 0, "embedding": [1.0]}],
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(EmbeddingError, match="Invalid embedding"):
            embed_texts(["Текст"], client=client, api_key="test-only-key")


def test_empty_key_is_rejected():
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY is empty"):
        embed_texts(["Текст"], api_key="")
