import psycopg
import pytest

import app.tools
from app.knowledge.chunking import chunker_version
from app.knowledge.embeddings import EmbeddingError
from app.knowledge.search import KnowledgeIndexNotReady
from test_tools import forbidden, run_tool


def report(query):
    content = "Правила сервиса."
    return {
        "query": query,
        "index_id": "f" * 64,
        "filters": {
            "tenant_id": "aurora",
            "role": "user",
            "status": "current",
            "chunker_version": chunker_version(),
        },
        "results": [{
            "document_id": "test_document",
            "version": 1,
            "title": "Правила",
            "scope": "public",
            "tenant_id": None,
            "source_kind": "manual",
            "chunker_version": chunker_version(),
            "chunk_id": 0,
            "start_offset": 0,
            "end_offset": len(content),
            "content": content,
            "score": 0.9,
        }],
        "embedding_usage": {
            "model": "text-embedding-3-small",
            "input_tokens": 3,
            "duration_ms": 1.0,
            "request_id": "test-request",
        },
    }


def test_search_uses_authenticated_scope(monkeypatch):
    calls = []

    def search(query, **kwargs):
        calls.append((query, kwargs))
        return report(query)

    monkeypatch.setattr(app.tools, "search_knowledge", search)
    result = run_tool("search_knowledge", {"query": "Лимиты"}, forbidden)

    assert result["ok"] is True
    assert calls == [("Лимиты", {
        "tenant_id": "aurora", "role": "user", "top_k": 4,
    })]
    assert result["data"]["results"][0]["document_id"] == "test_document"


@pytest.mark.parametrize("arguments", [
    {"query": "Лимиты", "tenant_id": "borealis"},
    {"query": "Лимиты", "role": "operator"},
    {"query": "Лимиты", "top_k": 0},
])
def test_model_cannot_override_scope_or_limits(monkeypatch, arguments):
    def search(*args, **kwargs):
        pytest.fail("Invalid arguments must not reach search")

    monkeypatch.setattr(app.tools, "search_knowledge", search)
    result = run_tool("search_knowledge", arguments, forbidden)

    assert result["error"]["code"] == "invalid_arguments"


def test_foreign_search_source_is_blocked(monkeypatch):
    def search(query, **kwargs):
        result = report(query)
        result["results"][0].update(
            scope="tenant",
            tenant_id="borealis",
            content="PRIVATE",
            end_offset=len("PRIVATE"),
        )
        return result

    monkeypatch.setattr(app.tools, "search_knowledge", search)
    result = run_tool("search_knowledge", {"query": "Лимиты"}, forbidden)

    assert result["error"]["code"] == "tool_access_denied"
    assert "data" not in result


@pytest.mark.parametrize("exception,code", [
    (KnowledgeIndexNotReady, "index_not_ready"),
    (EmbeddingError, "embedding_error"),
    (psycopg.OperationalError, "search_unavailable"),
])
def test_search_failures_are_controlled(monkeypatch, exception, code):
    def search(*args, **kwargs):
        raise exception("Internal diagnostic information")

    monkeypatch.setattr(app.tools, "search_knowledge", search)
    result = run_tool("search_knowledge", {"query": "Лимиты"}, forbidden)

    assert result["error"]["code"] == code
    assert "data" not in result
