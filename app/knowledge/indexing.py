import hashlib
import json
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.knowledge.chunking import chunker_version
from app.knowledge.embeddings import embed_texts, load_settings
from domain.db import connection_kwargs


def digest(value):
    serialized = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def index_profile():
    settings = load_settings()
    profile = {
        "model": settings.model,
        "dimensions": settings.dimensions,
        "input_version": settings.input_version,
        "chunker_version": chunker_version(),
    }
    return digest(profile), profile


def embedding_input(row):
    return f"{row['title']}\n\n{row['content']}"


def batches(rows, settings):
    batch = []
    byte_count = 0

    for row in rows:
        size = len(row["_text"].encode("utf-8"))
        if size > settings.max_text_bytes or size > settings.max_batch_bytes:
            raise ValueError("Chunk exceeds embedding input limits")

        if batch and (
            len(batch) >= settings.max_batch_size
            or byte_count + size > settings.max_batch_bytes
        ):
            yield batch
            batch = []
            byte_count = 0

        batch.append(row)
        byte_count += size

    if batch:
        yield batch


def index_corpus(embedder=embed_texts):
    settings = load_settings()
    index_id, profile = index_profile()
    embedded = 0
    tokens = 0

    with psycopg.connect(
        **connection_kwargs(), row_factory=dict_row
    ) as connection:
        # The session lock prevents concurrent index commands duplicating work.
        # It is released when this connection closes.
        connection.execute("SELECT pg_advisory_lock(3003)")
        connection.execute(
            """
            INSERT INTO knowledge.embedding_profiles (index_id, configuration)
            VALUES (%s, %s)
            ON CONFLICT (index_id) DO NOTHING
            """,
            (index_id, Jsonb(profile)),
        )

        rows = connection.execute(
            """
            SELECT c.*, d.title, e.source_hash AS stored_hash
            FROM knowledge.chunks AS c
            JOIN knowledge.documents AS d
              ON d.document_id = c.document_id AND d.version = c.version
            LEFT JOIN knowledge.chunk_embeddings AS e
              ON e.index_id = %s
             AND e.document_id = c.document_id
             AND e.version = c.version
             AND e.chunker_version = c.chunker_version
             AND e.chunk_id = c.chunk_id
            WHERE d.status = 'current' AND c.chunker_version = %s
            ORDER BY c.document_id, c.version, c.chunk_id
            """,
            (index_id, chunker_version()),
        ).fetchall()
        connection.commit()

        pending = []
        for row in rows:
            row["_text"] = embedding_input(row)
            row["_hash"] = digest(row["_text"])
            if row["stored_hash"] != row["_hash"]:
                pending.append(row)

        for batch in batches(pending, settings):
            result = embedder([row["_text"] for row in batch])
            if len(result.vectors) != len(batch) or result.model != settings.model:
                raise ValueError("Embedding batch does not match index profile")

            batch_id = uuid4()
            connection.execute(
                """
                INSERT INTO knowledge.embedding_batches
                    (batch_id, index_id, input_tokens, chunk_count,
                     duration_ms, provider_request_id)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    batch_id, index_id, result.input_tokens, len(batch),
                    result.duration_ms, result.request_id,
                ),
            )

            for row, vector in zip(batch, result.vectors):
                connection.execute(
                    """
                    INSERT INTO knowledge.chunk_embeddings
                        (index_id, document_id, version, chunker_version,
                         chunk_id, source_hash, embedding, batch_id)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s)
                    ON CONFLICT
                        (index_id, document_id, version, chunker_version, chunk_id)
                    DO UPDATE SET
                        source_hash = EXCLUDED.source_hash,
                        embedding = EXCLUDED.embedding,
                        batch_id = EXCLUDED.batch_id
                    """,
                    (
                        index_id, row["document_id"], row["version"],
                        row["chunker_version"], row["chunk_id"], row["_hash"],
                        json.dumps(vector, allow_nan=False), batch_id,
                    ),
                )
            connection.commit()
            embedded += len(batch)
            tokens += result.input_tokens

    return {
        "index_id": index_id,
        "embedded": embedded,
        "skipped": len(rows) - len(pending),
        "input_tokens": tokens,
    }


def main():
    print(json.dumps(index_corpus(), ensure_ascii=False))


if __name__ == "__main__":
    main()
