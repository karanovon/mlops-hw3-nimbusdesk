import json
import math

import psycopg
from psycopg.rows import dict_row

from app.knowledge.embeddings import embed_texts, load_settings
from app.knowledge.indexing import index_profile
from app.knowledge.store import ELIGIBLE_CHUNKS_SQL, access_parameters
from domain.db import connection_kwargs


class KnowledgeIndexNotReady(RuntimeError):
    pass


def validate_top_k(top_k):
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer between 1 and 10")


def rank_chunks(vector, *, tenant_id, role, top_k=4):
    validate_top_k(top_k)
    parameters = access_parameters(tenant_id=tenant_id, role=role)
    settings = load_settings()

    if (
        not isinstance(vector, list)
        or len(vector) != settings.dimensions
        or any(type(value) not in (int, float) for value in vector)
        or not all(math.isfinite(value) for value in vector)
        or not any(vector)
    ):
        raise ValueError("Invalid query vector")

    index_id, _ = index_profile()
    encoded_vector = json.dumps(vector, allow_nan=False)
    eligible = f"WITH eligible AS MATERIALIZED ({ELIGIBLE_CHUNKS_SQL})"
    matching = """
        e.index_id = %s
        AND e.document_id = c.document_id
        AND e.version = c.version
        AND e.chunker_version = c.chunker_version
        AND e.chunk_id = c.chunk_id
    """

    with psycopg.connect(
        **connection_kwargs(), row_factory=dict_row
    ) as connection:
        connection.execute(
            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
        )
        readiness = connection.execute(
            eligible + """
            SELECT count(*) FILTER (WHERE e.index_id IS NULL) AS missing
            FROM eligible AS c
            LEFT JOIN knowledge.chunk_embeddings AS e ON
            """ + matching,
            (*parameters, index_id),
        ).fetchone()

        if readiness["missing"]:
            raise KnowledgeIndexNotReady(
                "Accessible current documents need indexing; run make index"
            )

        rows = connection.execute(
            eligible + """
            SELECT c.*, 1 - (e.embedding <=> %s::vector) AS score
            FROM eligible AS c
            JOIN knowledge.chunk_embeddings AS e ON
            """ + matching + """
            ORDER BY score DESC, c.document_id, c.version, c.chunk_id
            LIMIT %s
            """,
            (*parameters, encoded_vector, index_id, top_k),
        ).fetchall()

    return rows


def search_knowledge(query, *, tenant_id, role, top_k=4, embedder=embed_texts):
    validate_top_k(top_k)
    access_parameters(tenant_id=tenant_id, role=role)

    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError("Query must contain 1 to 2000 characters")

    batch = embedder([query.strip()])
    settings = load_settings()
    if len(batch.vectors) != 1 or batch.model != settings.model:
        raise ValueError("Unexpected query embedding response")

    results = rank_chunks(
        batch.vectors[0],
        tenant_id=tenant_id,
        role=role,
        top_k=top_k,
    )
    index_id, profile = index_profile()

    return {
        "query": query,
        "index_id": index_id,
        "filters": {
            "tenant_id": tenant_id,
            "role": role,
            "status": "current",
            "chunker_version": profile["chunker_version"],
        },
        "results": results,
        "embedding_usage": {
            "model": batch.model,
            "input_tokens": batch.input_tokens,
            "duration_ms": batch.duration_ms,
            "request_id": batch.request_id,
        },
    }
