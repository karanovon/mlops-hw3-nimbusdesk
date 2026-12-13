import psycopg

from app.knowledge.embeddings import EmbeddingBatch
from app.knowledge.indexing import index_corpus
from app.knowledge.ingest import ingest_documents
from domain.db import connection_kwargs


def document(version=1):
    return {
        "document_id": "index_test",
        "version": version,
        "title": "Проверка индекса",
        "text": f"Правила сервиса, версия {version}.",
        "scope": "public",
        "tenant_id": None,
        "status": "current",
        "source_kind": "manual",
    }


def fake_embedder(texts):
    vector = [1.0] + [0.0] * 1535
    return EmbeddingBatch(
        vectors=[vector[:] for _ in texts],
        input_tokens=7,
        model="text-embedding-3-small",
        duration_ms=1.0,
        request_id="test-request",
    )


def test_repeated_indexing_skips_provider(client):
    ingest_documents([document()])
    first = index_corpus(embedder=fake_embedder)

    def forbidden(texts):
        raise AssertionError("Already indexed chunks must not call provider")

    second = index_corpus(embedder=forbidden)

    assert first["embedded"] == 1
    assert first["input_tokens"] == 7
    assert second["embedded"] == 0
    assert second["skipped"] == 1
    assert second["input_tokens"] == 0
    assert first["index_id"] == second["index_id"]


def test_new_version_is_indexed_and_usage_is_preserved(client):
    ingest_documents([document(version=1)])
    index_corpus(embedder=fake_embedder)

    ingest_documents([document(version=2)])
    result = index_corpus(embedder=fake_embedder)

    assert result["embedded"] == 1

    with psycopg.connect(**connection_kwargs()) as connection:
        versions = connection.execute(
            """
            SELECT version FROM knowledge.chunk_embeddings ORDER BY version
            """
        ).fetchall()
        tokens, calls = connection.execute(
            """
            SELECT sum(input_tokens), count(*)
            FROM knowledge.embedding_batches
            """
        ).fetchone()

    assert versions == [(1,), (2,)]
    assert tokens == 14
    assert calls == 2
