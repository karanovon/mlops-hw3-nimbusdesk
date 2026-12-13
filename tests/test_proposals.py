import psycopg
import pytest

from conftest import auth
from domain.db import connection_kwargs


DRAFT = {
    "service_id": "search",
    "subject": "Не находится файл",
    "description": "Поиск не находит report.csv",
    "priority": "P3",
}


def ticket_count():
    with psycopg.connect(**connection_kwargs()) as connection:
        return connection.execute(
            "SELECT count(*) FROM domain.tickets"
        ).fetchone()[0]


def prepare(client):
    response = client.post(
        "/ticket-proposals",
        json=DRAFT,
        headers=auth("alice"),
    )
    assert response.status_code == 201
    return response.json()


def test_prepare_does_not_create_ticket(client):
    before = ticket_count()
    proposal = prepare(client)

    assert proposal["proposal_id"]
    assert proposal["version"] == 1
    assert proposal["status"] == "pending"
    assert proposal["ticket_id"] is None
    assert len(proposal["content_hash"]) == 64
    assert proposal["content"] == DRAFT
    assert ticket_count() == before


def test_revision_changes_version_and_hash(client):
    before = ticket_count()
    original = prepare(client)
    revised = {**DRAFT, "description": "Проблема только с report.csv"}

    response = client.put(
        f"/ticket-proposals/{original['proposal_id']}",
        json=revised,
        headers=auth("alice"),
    )
    assert response.status_code == 200
    updated = response.json()

    assert updated["proposal_id"] == original["proposal_id"]
    assert updated["version"] == original["version"] + 1
    assert updated["content_hash"] != original["content_hash"]
    assert updated["content"] == revised
    assert updated["status"] == "pending"
    assert ticket_count() == before


@pytest.mark.parametrize("user", ["anton", "olga", "boris"])
def test_other_users_cannot_revise_proposal(client, user):
    original = prepare(client)
    response = client.put(
        f"/ticket-proposals/{original['proposal_id']}",
        json={**DRAFT, "subject": "Чужое изменение"},
        headers=auth(user),
    )
    assert response.status_code == 404


def test_cannot_set_proposal_owner(client):
    before = ticket_count()
    response = client.post(
        "/ticket-proposals",
        json={**DRAFT, "tenant_id": "borealis", "user_id": "boris"},
        headers=auth("alice"),
    )
    assert response.status_code == 422
    assert ticket_count() == before
