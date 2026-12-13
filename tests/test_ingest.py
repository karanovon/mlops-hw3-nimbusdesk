import json
from pathlib import Path

import psycopg
import pytest

from app.knowledge.ingest import ingest_documents
from domain.db import connection_kwargs


def document(**changes):
    return {
        "document_id": "test_document",
        "version": 1,
        "title": "Тестовый документ",
        "text": "Первоначальные правила сервиса.",
        "scope": "public",
        "tenant_id": None,
        "status": "current",
        "source_kind": "manual",
        **changes,
    }


def test_corpus_repeated_ingest_creates_no_duplicates(client):
    path = Path(__file__).resolve().parents[1] / "data/knowledge.jsonl"
    documents = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    first = ingest_documents(documents)
    second = ingest_documents(documents)

    assert first == second == {
        "documents": 27, "current": 22, "chunks": 27,
    }


def test_update_and_old_seed_do_not_restore_old_version(client):
    original = document()
    updated = document(version=2, text="Новые правила сервиса.")

    ingest_documents([original])
    ingest_documents([updated])
    ingest_documents([original])

    with psycopg.connect(**connection_kwargs()) as connection:
        rows = connection.execute(
            """
            SELECT version, status FROM knowledge.documents
            WHERE document_id = %s ORDER BY version
            """,
            ("test_document",),
        ).fetchall()

    assert rows == [(1, "obsolete"), (2, "current")]


def test_changed_content_requires_new_version_and_rolls_back(client):
    original = document()
    ingest_documents([original])

    with pytest.raises(ValueError, match="Content changed"):
        ingest_documents([
            document(document_id="another_document"),
            document(text="Другой текст с прежней версией."),
        ])

    with psycopg.connect(**connection_kwargs()) as connection:
        rows = connection.execute(
            "SELECT document_id, body FROM knowledge.documents"
        ).fetchall()

    assert rows == [("test_document", original["text"])]


def test_persisted_chunks_match_source_offsets(client):
    text = "Длинный документ с Unicode 🙂. " * 100
    ingest_documents([document(text=text)])

    with psycopg.connect(**connection_kwargs()) as connection:
        chunks = connection.execute(
            """
            SELECT start_offset, end_offset, content
            FROM knowledge.chunks ORDER BY chunk_id
            """
        ).fetchall()

    assert len(chunks) > 1
    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(text)

    for start, end, content in chunks:
        assert content == text[start:end]
