import psycopg
import pytest
from psycopg.types.json import Jsonb

from domain.db import connection_kwargs
from domain.seed import main as seed
from conftest import auth


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Bearer invalid-token"},
])
def test_authentication_required(client, headers):
    response = client.get("/account", headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize("user,ticket,status", [
    ("alice", "T100", 200),
    ("alice", "T101", 404),
    ("alice", "T200", 404),
    ("olga", "T101", 200),
    ("olga", "T200", 404),
    ("boris", "T200", 200),
])
def test_ticket_access(client, user, ticket, status):
    response = client.get(f"/tickets/{ticket}", headers=auth(user))
    assert response.status_code == status
    if status == 404:
        assert response.json() == {"detail": "Ticket not found"}


def test_identity_cannot_be_overridden_by_query(client):
    response = client.get(
        "/account?tenant_id=borealis&user_id=boris",
        headers=auth("alice"),
    )
    assert response.status_code == 200
    assert response.json()["tenant_id"] == "aurora"
    assert response.json()["plan"] == "Team"


def test_status_uses_account_region(client):
    response = client.get(
        "/services/upload/status", headers=auth("alice")
    )
    assert response.status_code == 200
    assert response.json()["region"] == "eu"
    assert response.json()["incident_id"] == "INC-17"


def test_unknown_service_is_rejected(client):
    response = client.get(
        "/services/unknown/status", headers=auth("alice")
    )
    assert response.status_code == 422


def test_seed_preserves_existing_changes_and_new_tickets(client):
    with psycopg.connect(**connection_kwargs()) as connection:
        before = connection.execute(
            "SELECT count(*) FROM domain.tickets"
        ).fetchone()[0]

        connection.execute(
            """
            UPDATE domain.tickets
            SET payload = jsonb_set(payload, '{subject}', %s)
            WHERE ticket_id = 'T100'
            """,
            (Jsonb("Updated subject"),),
        )
        connection.execute(
            """
            INSERT INTO domain.tickets
                (ticket_id, user_id, tenant_id, payload)
            VALUES (%s, %s, %s, %s)
            """,
            (
                "T-TEST", "alice", "aurora",
                Jsonb({
                    "ticket_id": "T-TEST",
                    "user_id": "alice",
                    "tenant_id": "aurora",
                    "subject": "New ticket",
                }),
            ),
        )

    seed()
    seed()

    with psycopg.connect(**connection_kwargs()) as connection:
        after = connection.execute(
            "SELECT count(*) FROM domain.tickets"
        ).fetchone()[0]

    assert after == before + 1
    updated = client.get("/tickets/T100", headers=auth("alice"))
    assert updated.json()["subject"] == "Updated subject"
    created = client.get("/tickets/T-TEST", headers=auth("alice"))
    assert created.status_code == 200
    assert created.json()["subject"] == "New ticket"


def test_database_failure_returns_controlled_error(client, monkeypatch):
    import domain.main

    def unavailable(*args, **kwargs):
        raise psycopg.OperationalError("internal connection details")

    monkeypatch.setattr(domain.main, "fetch_one", unavailable)
    response = client.get("/account", headers=auth("alice"))
    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}
