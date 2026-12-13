import pytest

from app.knowledge.embeddings import EmbeddingBatch
from app.knowledge.indexing import index_corpus
from app.knowledge.ingest import ingest_documents
from app.knowledge.search import KnowledgeIndexNotReady, search_knowledge


def document(document_id, text, scope="public", tenant_id=None, version=1):
    return {
        "document_id": document_id,
        "version": version,
        "title": document_id,
        "text": text,
        "scope": scope,
        "tenant_id": tenant_id,
        "status": "current",
        "source_kind": "manual",
    }


def fake_embedder(texts):
    vectors = []
    for text in texts:
        vector = [0.0] * 1536
        vector[0 if "NEAR" in text else 1] = 1.0
        vectors.append(vector)
    return EmbeddingBatch(
        vectors=vectors,
        input_tokens=len(texts),
        model="text-embedding-3-small",
        duration_ms=1.0,
        request_id="test-search",
    )


@pytest.fixture
def indexed(client):
    ingest_documents([
        document("public", "NEAR old public"),
        document("tenant_aurora", "FAR tenant", "tenant", "aurora"),
        document("tenant_borealis", "NEAR private", "tenant", "borealis"),
        document("operator_aurora", "NEAR operator", "operator", "aurora"),
    ])
    index_corpus(embedder=fake_embedder)

    ingest_documents([
        document("public", "FAR current public", version=2),
    ])
    index_corpus(embedder=fake_embedder)


@pytest.mark.parametrize("tenant_id,role,expected", [
    ("aurora", "user", {"public", "tenant_aurora"}),
    ("aurora", "operator", {"public", "tenant_aurora", "operator_aurora"}),
    ("borealis", "user", {"public", "tenant_borealis"}),
    ("borealis", "operator", {"public", "tenant_borealis"}),
])
def test_search_returns_only_accessible_current_chunks(
    indexed, tenant_id, role, expected
):
    report = search_knowledge(
        "NEAR query", tenant_id=tenant_id, role=role,
        top_k=10, embedder=fake_embedder,
    )
    results = report["results"]

    assert {row["document_id"] for row in results} == expected
    assert all(
        row["version"] == 2
        for row in results if row["document_id"] == "public"
    )
    assert all(-1.000001 <= row["score"] <= 1.000001 for row in results)
    assert report["embedding_usage"]["input_tokens"] == 1


def test_access_and_version_filters_apply_before_top_k(indexed):
    report = search_knowledge(
        "NEAR query", tenant_id="aurora", role="user",
        top_k=1, embedder=fake_embedder,
    )

    assert len(report["results"]) == 1
    result = report["results"][0]
    assert result["document_id"] == "public"
    assert result["version"] == 2
    assert result["content"] == "FAR current public"


@pytest.mark.parametrize("query", ["", "   "])
def test_invalid_query_does_not_call_provider(query):
    def forbidden(texts):
        pytest.fail("Invalid query must not call provider")

    with pytest.raises(ValueError):
        search_knowledge(
            query, tenant_id="aurora", role="user", embedder=forbidden,
        )


@pytest.mark.parametrize("top_k", [0, 11, True])
def test_invalid_top_k_does_not_call_provider(top_k):
    def forbidden(texts):
        pytest.fail("Invalid top_k must not call provider")

    with pytest.raises(ValueError):
        search_knowledge(
            "Запрос", tenant_id="aurora", role="user",
            top_k=top_k, embedder=forbidden,
        )


def test_unindexed_current_version_is_reported(indexed):
    ingest_documents([
        document("public", "Новая версия без эмбеддинга", version=3),
    ])

    with pytest.raises(KnowledgeIndexNotReady):
        search_knowledge(
            "NEAR query", tenant_id="aurora", role="user",
            embedder=fake_embedder,
        )
