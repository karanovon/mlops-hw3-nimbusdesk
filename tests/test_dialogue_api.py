from uuid import UUID

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.auth import AuthContext, Principal, authenticate
from app.main import app as agent_app
from app.storage.bootstrap import initialize
from domain.db import connection_kwargs


ALICE = Principal(user_id="alice", tenant_id="aurora", role="user")


@pytest.fixture
def dialogue_web(client):
    # The existing client fixture provides a separate temporary database.
    initialize()
    current = {"principal": ALICE}

    def identity():
        return AuthContext(
            principal=current["principal"], token="test-only-token",
        )

    agent_app.dependency_overrides[authenticate] = identity
    try:
        with TestClient(agent_app) as api:
            yield api, current
    finally:
        agent_app.dependency_overrides.pop(authenticate, None)


def create(api):
    response = api.post("/dialogues", json={"title": "Загрузка файлов"})
    assert response.status_code == 201
    return response.json()


def test_create_list_and_read_dialogue_from_database(dialogue_web):
    api, _ = dialogue_web
    dialogue = create(api)
    dialogue_id = dialogue["dialogue_id"]

    assert UUID(dialogue_id)
    assert dialogue["title"] == "Загрузка файлов"
    assert api.get(f"/dialogues/{dialogue_id}").json() == dialogue
    assert api.get("/dialogues").json()["dialogues"] == [dialogue]
    assert api.get(f"/dialogues/{dialogue_id}/messages").json()["messages"] == []

    with psycopg.connect(**connection_kwargs()) as connection:
        stored = connection.execute(
            """
            SELECT user_id, tenant_id, title
            FROM agent.dialogues WHERE dialogue_id = %s
            """,
            (UUID(dialogue_id),),
        ).fetchone()

    assert stored == ("alice", "aurora", "Загрузка файлов")


@pytest.mark.parametrize("principal", [
    Principal(user_id="anton", tenant_id="aurora", role="user"),
    Principal(user_id="olga", tenant_id="aurora", role="operator"),
    Principal(user_id="boris", tenant_id="borealis", role="user"),
])
def test_other_users_cannot_read_dialogue(dialogue_web, principal):
    api, current = dialogue_web
    dialogue_id = create(api)["dialogue_id"]

    current["principal"] = principal

    assert api.get(f"/dialogues/{dialogue_id}").status_code == 404
    assert api.get(f"/dialogues/{dialogue_id}/messages").status_code == 404
    assert api.get("/dialogues").json()["dialogues"] == []

    current["principal"] = ALICE
    assert api.get(f"/dialogues/{dialogue_id}").status_code == 200


@pytest.mark.parametrize("field,value", [
    ("user_id", "boris"),
    ("tenant_id", "borealis"),
])
def test_client_cannot_choose_dialogue_owner(dialogue_web, field, value):
    api, _ = dialogue_web

    response = api.post("/dialogues", json={
        "title": "Подмена владельца", field: value,
    })

    assert response.status_code == 422
    assert api.get("/dialogues").json()["dialogues"] == []


def test_reinitializing_schema_preserves_dialogues(dialogue_web):
    api, _ = dialogue_web
    dialogue = create(api)

    initialize()
    initialize()

    response = api.get(f"/dialogues/{dialogue['dialogue_id']}")
    assert response.status_code == 200
    assert response.json() == dialogue
