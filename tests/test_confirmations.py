import pytest

import psycopg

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
        "/ticket-proposals", json=DRAFT, headers=auth("alice")
    )
    assert response.status_code == 201
    return response.json()


def confirm(client, proposal, key="create-1", user="alice"):
    return client.post(
        f"/ticket-proposals/{proposal['proposal_id']}/confirm",
        json={
            "version": proposal["version"],
            "content_hash": proposal["content_hash"],
        },
        headers={**auth(user), "Idempotency-Key": key},
    )


def test_confirm_creates_once_even_with_different_keys(client):
    before = ticket_count()
    proposal = prepare(client)

    first = confirm(client, proposal)
    assert first.status_code == 200
    result = first.json()

    repeat = confirm(client, proposal)
    other_key = confirm(client, proposal, key="create-2")

    assert repeat.status_code == 200
    assert other_key.status_code == 200
    assert repeat.json() == result
    assert other_key.json() == result
    assert ticket_count() == before + 1

    ticket = client.get(
        f"/tickets/{result['ticket_id']}", headers=auth("alice")
    )
    assert ticket.status_code == 200
    assert ticket.json()["subject"] == DRAFT["subject"]
    assert ticket.json()["user_id"] == "alice"
    assert ticket.json()["tenant_id"] == "aurora"


def test_stale_confirmation_creates_nothing(client):
    before = ticket_count()
    original = prepare(client)

    edit = client.put(
        f"/ticket-proposals/{original['proposal_id']}",
        json={**DRAFT, "description": "Проблема только с report.csv"},
        headers=auth("alice"),
    )
    assert edit.status_code == 200

    assert confirm(client, original).status_code == 409
    assert ticket_count() == before

    # A rejected request must not consume the idempotency key.
    assert confirm(client, edit.json()).status_code == 200
    assert ticket_count() == before + 1


def test_confirmation_requires_idempotency_key(client):
    before = ticket_count()
    proposal = prepare(client)

    response = client.post(
        f"/ticket-proposals/{proposal['proposal_id']}/confirm",
        json={
            "version": proposal["version"],
            "content_hash": proposal["content_hash"],
        },
        headers=auth("alice"),
    )

    assert response.status_code == 422
    assert ticket_count() == before


@pytest.mark.parametrize("user", ["anton", "olga", "boris"])
def test_other_users_cannot_confirm(client, user):
    before = ticket_count()
    proposal = prepare(client)

    assert confirm(client, proposal, user=user).status_code == 404
    assert ticket_count() == before


def test_same_key_cannot_confirm_another_proposal(client):
    before = ticket_count()
    first = prepare(client)
    second = prepare(client)

    assert confirm(client, first).status_code == 200
    response = confirm(client, second)

    assert response.status_code == 409
    assert ticket_count() == before + 1


def test_submitted_proposal_cannot_be_edited(client):
    proposal = prepare(client)
    assert confirm(client, proposal).status_code == 200

    response = client.put(
        f"/ticket-proposals/{proposal['proposal_id']}",
        json={**DRAFT, "subject": "Изменение после отправки"},
        headers=auth("alice"),
    )
    assert response.status_code == 409


@pytest.mark.parametrize("field,value", [
    ("version", 2),
    ("content_hash", "0" * 64),
])
def test_mismatched_confirmation_creates_nothing(client, field, value):
    before = ticket_count()
    proposal = prepare(client)
    confirmation = {
        "version": proposal["version"],
        "content_hash": proposal["content_hash"],
        field: value,
    }

    response = client.post(
        f"/ticket-proposals/{proposal['proposal_id']}/confirm",
        json=confirmation,
        headers={**auth("alice"), "Idempotency-Key": "mismatch-1"},
    )
    assert response.status_code == 409
    assert ticket_count() == before


class DropFirstConfirmationResponse:
    """Drop a successful response before sending its headers to the client."""

    def __init__(self, app):
        self.app = app
        self.dropped = False

    async def __call__(self, scope, receive, send):
        async def send_with_failure(message):
            if (
                scope["type"] == "http"
                and scope["path"].endswith("/confirm")
                and message["type"] == "http.response.start"
                and message["status"] == 200
                and not self.dropped
            ):
                self.dropped = True
                raise ConnectionError("Simulated lost write response")
            await send(message)

        await self.app(scope, receive, send_with_failure)


def test_retry_after_lost_response_returns_existing_ticket(client):
    from fastapi.testclient import TestClient

    before = ticket_count()
    proposal = prepare(client)
    faulty_app = DropFirstConfirmationResponse(client.app)

    with TestClient(faulty_app) as faulty_client:
        with pytest.raises(ConnectionError, match="Simulated lost write response"):
            confirm(faulty_client, proposal, key="lost-response-1")

    assert faulty_app.dropped
    assert ticket_count() == before + 1

    with psycopg.connect(**connection_kwargs()) as connection:
        saved_ticket_id = connection.execute(
            """
            SELECT ticket_id
            FROM domain.ticket_proposals
            WHERE proposal_id = %s
            """,
            (proposal["proposal_id"],),
        ).fetchone()[0]

    retry = confirm(client, proposal, key="lost-response-1")
    assert retry.status_code == 200
    assert retry.json()["ticket_id"] == saved_ticket_id
    assert ticket_count() == before + 1


@pytest.mark.parametrize("same_key", [True, False])
def test_concurrent_confirmations_create_one_ticket(client, same_key):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    before = ticket_count()
    proposal = prepare(client)
    barrier = Barrier(2)

    def send_confirmation(index):
        key = "parallel-same" if same_key else f"parallel-{index}"
        barrier.wait(timeout=10)
        return confirm(client, proposal, key=key)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(send_confirmation, range(2)))

    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert ticket_count() == before + 1
