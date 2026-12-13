import hashlib
import json
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from app.knowledge.chunking import chunker_version, split_text
from domain.db import connection_kwargs

ROOT = Path(__file__).resolve().parents[2]

CONTENT_FIELDS = (
    "document_id", "version", "title", "text",
    "scope", "tenant_id", "source_kind",
)


def fingerprint(document):
    content = {key: document[key] for key in CONTENT_FIELDS}
    serialized = json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def ingest_documents(documents, size=800, overlap=100):
    documents = list(documents)
    current_ids = set()

    for document in documents:
        if document["status"] not in {"current", "obsolete"}:
            raise ValueError("Unknown document status")
        if not document["text"].strip():
            raise ValueError("Document text must not be empty")
        if document["status"] == "current":
            if document["document_id"] in current_ids:
                raise ValueError("Multiple current versions in input")
            current_ids.add(document["document_id"])

    with psycopg.connect(
        **connection_kwargs(), row_factory=dict_row
    ) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(3002)")
        connection.execute(
            (ROOT / "app/knowledge/schema.sql").read_text(encoding="utf-8")
        )

        for document in documents:
            document_id = document["document_id"]
            version = document["version"]
            digest = fingerprint(document)

            existing = connection.execute(
                """
                SELECT content_hash FROM knowledge.documents
                WHERE document_id = %s AND version = %s
                """,
                (document_id, version),
            ).fetchone()

            if existing and existing["content_hash"] != digest:
                raise ValueError(
                    f"Content changed without a new version: "
                    f"{document_id} v{version}"
                )

            # Insert inactive, then activate after saving all its chunks.
            connection.execute(
                """
                INSERT INTO knowledge.documents
                    (document_id, version, title, body, scope, tenant_id,
                     status, source_kind, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s, 'obsolete', %s, %s)
                ON CONFLICT (document_id, version) DO NOTHING
                """,
                (
                    document_id, version, document["title"], document["text"],
                    document["scope"], document["tenant_id"],
                    document["source_kind"], digest,
                ),
            )

            for chunk in split_text(document["text"], size, overlap):
                connection.execute(
                    """
                    INSERT INTO knowledge.chunks
                        (document_id, version, chunker_version, chunk_id,
                         start_offset, end_offset, content)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT
                        (document_id, version, chunker_version, chunk_id)
                    DO NOTHING
                    """,
                    (
                        document_id, version, chunker_version(size, overlap),
                        chunk.chunk_id, chunk.start_offset,
                        chunk.end_offset, chunk.content,
                    ),
                )

            if document["status"] == "current":
                active = connection.execute(
                    """
                    SELECT version FROM knowledge.documents
                    WHERE document_id = %s AND status = 'current'
                    """,
                    (document_id,),
                ).fetchone()

                if active is None or active["version"] < version:
                    connection.execute(
                        """
                        UPDATE knowledge.documents SET status = 'obsolete'
                        WHERE document_id = %s AND status = 'current'
                        """,
                        (document_id,),
                    )
                    connection.execute(
                        """
                        UPDATE knowledge.documents SET status = 'current'
                        WHERE document_id = %s AND version = %s
                        """,
                        (document_id, version),
                    )

        counts = connection.execute(
            """
            SELECT
                (SELECT count(*) FROM knowledge.documents) AS documents,
                (SELECT count(*) FROM knowledge.documents
                    WHERE status = 'current') AS current,
                (SELECT count(*) FROM knowledge.chunks) AS chunks
            """
        ).fetchone()

    return counts


def main():
    path = ROOT / "data/knowledge.jsonl"
    documents = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = ingest_documents(documents)
    print(
        f"Knowledge seeded: documents={counts['documents']}, "
        f"current={counts['current']}, chunks={counts['chunks']}"
    )


if __name__ == "__main__":
    main()
