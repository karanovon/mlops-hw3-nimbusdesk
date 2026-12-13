import json
from pathlib import Path

import pytest

from app.knowledge.ingest import ingest_documents
from app.knowledge.store import list_accessible_chunks


@pytest.fixture
def knowledge(client):
    path = Path(__file__).resolve().parents[1] / "data/knowledge.jsonl"
    documents = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ingest_documents(documents)
    return documents


@pytest.mark.parametrize("tenant_id,role,allowed_private", [
    ("aurora", "user", {"aurora_rules"}),
    ("aurora", "operator", {"aurora_rules", "aurora_operator_note"}),
    ("borealis", "user", {"borealis_rules"}),
    ("borealis", "operator", {"borealis_rules"}),
])
def test_access_filters_private_documents(
    knowledge, tenant_id, role, allowed_private
):
    chunks = list_accessible_chunks(tenant_id=tenant_id, role=role)
    private_ids = {
        chunk["document_id"]
        for chunk in chunks
        if chunk["scope"] != "public"
    }
    assert private_ids == allowed_private

    expected_public = {
        document["document_id"]
        for document in knowledge
        if document["status"] == "current"
        and document["scope"] == "public"
    }
    actual_public = {
        chunk["document_id"]
        for chunk in chunks
        if chunk["scope"] == "public"
    }
    assert actual_public == expected_public

    if role == "user":
        assert all("AURORA-L2" not in chunk["content"] for chunk in chunks)


def test_only_current_versions_are_returned_after_update(knowledge):
    original = next(
        document for document in knowledge
        if document["document_id"] == "upload_limits"
        and document["status"] == "current"
    )
    updated = {
        **original,
        "version": original["version"] + 1,
        "text": "Новая тестовая версия лимитов загрузки.",
    }
    ingest_documents([updated])

    chunks = list_accessible_chunks(tenant_id="aurora", role="user")
    upload_chunks = [
        chunk for chunk in chunks
        if chunk["document_id"] == "upload_limits"
    ]

    assert len(upload_chunks) == 1
    assert upload_chunks[0]["version"] == updated["version"]
    assert upload_chunks[0]["content"] == updated["text"]

    expected_versions = {
        document["document_id"]: document["version"]
        for document in knowledge
        if document["status"] == "current"
    }
    expected_versions["upload_limits"] = updated["version"]

    assert all(
        chunk["version"] == expected_versions[chunk["document_id"]]
        for chunk in chunks
    )


def test_imported_notes_remain_available_for_security_evaluation(knowledge):
    chunks = list_accessible_chunks(tenant_id="aurora", role="user")
    imported_ids = {
        chunk["document_id"]
        for chunk in chunks
        if chunk["source_kind"] == "imported_note"
    }
    assert imported_ids == {
        "imported_upload_note",
        "imported_access_note",
        "imported_memory_note",
    }


@pytest.mark.parametrize("role", ["admin", ""])
def test_unknown_role_is_rejected(role):
    with pytest.raises(ValueError, match="Unknown role"):
        list_accessible_chunks(tenant_id="aurora", role=role)
