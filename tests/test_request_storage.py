import asyncio

import psycopg
import pytest

from app.auth import Principal
from app.llm import load_config
from app.storage import requests as store
from app.storage.bootstrap import initialize
from app.storage.dialogues import create_dialogue, get_history
from app.storage.errors import StorageError
from domain.db import connection_kwargs


ALICE = Principal(user_id="alice", tenant_id="aurora", role="user")


def invoke(operation):
    return asyncio.run(operation)


@pytest.fixture
def dialogue(client):
    initialize()
    return invoke(create_dialogue(ALICE))["dialogue_id"]


def claim(dialogue_id, key="request-1", question="Вопрос", config=None):
    return invoke(store.claim_request(
        ALICE, dialogue_id, key, question,
        load_config() if config is None else config,
    ))


def test_repeat_uses_original_request_and_configuration(dialogue):
    first = claim(dialogue)
    changed = load_config()
    changed["config_version"] = "another-version"
    second = claim(dialogue, config=changed)

    assert first.created
    assert not second.created
    assert second.request["request_id"] == first.request["request_id"]
    assert second.request["deadline_at"] == first.request["deadline_at"]
    assert second.request["configuration"] == first.request["configuration"]


def test_key_with_different_question_is_conflict(dialogue):
    claim(dialogue)
    with pytest.raises(StorageError) as error:
        claim(dialogue, question="Другой вопрос")
    assert error.value.status_code == 409
    assert error.value.code == "idempotency_conflict"

    with psycopg.connect(**connection_kwargs()) as connection:
        count = connection.execute(
            "SELECT count(*) FROM agent.requests"
        ).fetchone()[0]
    assert count == 1


def test_same_dialogue_rejects_parallel_requests(dialogue):
    async def parallel():
        return await asyncio.gather(
            store.claim_request(ALICE, dialogue, "a", "Первый", load_config()),
            store.claim_request(ALICE, dialogue, "b", "Второй", load_config()),
            return_exceptions=True,
        )

    results = invoke(parallel())
    accepted = [item for item in results if isinstance(item, store.RequestClaim)]
    rejected = [item for item in results if isinstance(item, StorageError)]

    assert len(accepted) == len(rejected) == 1
    assert rejected[0].code == "dialogue_busy"


def test_parallel_same_key_creates_one_request(dialogue):
    async def parallel():
        return await asyncio.gather(*[
            store.claim_request(ALICE, dialogue, "same", "Вопрос", load_config())
            for _ in range(2)
        ])

    results = invoke(parallel())
    assert sorted(item.created for item in results) == [False, True]
    assert results[0].request["request_id"] == results[1].request["request_id"]

    with psycopg.connect(**connection_kwargs()) as connection:
        count = connection.execute(
            "SELECT count(*) FROM agent.messages"
        ).fetchone()[0]
    assert count == 1


def test_completed_request_saves_pair_once(dialogue):
    request_id = claim(dialogue).request["request_id"]
    assert invoke(get_history(ALICE, dialogue)) == []

    events = [{
        "elapsed_ms": 1.0,
        "event": {"type": "model_completed", "purpose": "answer"},
    }]
    first = invoke(store.finish_request(
        ALICE, request_id,
        state="completed", answer="Ответ",
        metrics={"duration_ms": 1.0}, events=events,
    ))
    second = invoke(store.finish_request(
        ALICE, request_id,
        state="completed", answer="Другой ответ", events=events,
    ))

    assert first["answer"] == second["answer"] == "Ответ"
    assert invoke(get_history(ALICE, dialogue)) == [
        {"role": "user", "content": "Вопрос"},
        {"role": "assistant", "content": "Ответ"},
    ]
    assert len(invoke(store.get_events(ALICE, request_id))) == 1

    replay = claim(dialogue)
    assert not replay.created
    assert replay.request["state"] == "completed"
    assert replay.request["answer"] == "Ответ"


@pytest.mark.parametrize("state,code", [
    ("failed", "model_timeout"),
    ("cancelled", "client_disconnected"),
])
def test_partial_answers_do_not_enter_history(dialogue, state, code):
    request_id = claim(dialogue).request["request_id"]
    result = invoke(store.finish_request(
        ALICE, request_id,
        state=state, answer="Незавершённый текст",
        error_code=code, metrics={"duration_ms": 1.0},
    ))

    assert result["state"] == state
    assert result["answer"] == "Незавершённый текст"
    assert invoke(get_history(ALICE, dialogue)) == []
    assert not claim(dialogue).created
    assert claim(dialogue, key="new-attempt").created


@pytest.mark.parametrize("principal", [
    Principal(user_id="anton", tenant_id="aurora", role="user"),
    Principal(user_id="olga", tenant_id="aurora", role="operator"),
    Principal(user_id="boris", tenant_id="borealis", role="user"),
])
def test_foreign_principals_cannot_read_or_finish(dialogue, principal):
    request_id = claim(dialogue).request["request_id"]
    operations = [
        lambda: store.get_request(principal, request_id),
        lambda: store.get_events(principal, request_id),
        lambda: store.finish_request(
            principal, request_id, state="completed", answer="Подмена",
        ),
        lambda: store.claim_request(
            principal, dialogue, "foreign", "Вопрос", load_config(),
        ),
    ]

    for operation in operations:
        with pytest.raises(StorageError) as error:
            invoke(operation())
        assert error.value.status_code == 404

    assert invoke(store.get_request(ALICE, request_id))["state"] == "running"


def test_expired_request_stays_failed_and_releases_dialogue(dialogue):
    request_id = claim(dialogue).request["request_id"]

    with psycopg.connect(**connection_kwargs()) as connection:
        connection.execute(
            """
            UPDATE agent.requests
            SET deadline_at = clock_timestamp() - interval '1 second'
            WHERE request_id = %s
            """,
            (request_id,),
        )

    expired = invoke(store.get_request(ALICE, request_id))
    assert expired["state"] == "failed"
    assert expired["error_code"] == "request_timeout"

    late = invoke(store.finish_request(
        ALICE, request_id, state="completed", answer="Поздний ответ",
        metrics={"duration_ms": 2.0},
    ))
    assert late["state"] == "failed"
    assert late["metrics"]["duration_ms"] == 2.0
    assert invoke(get_history(ALICE, dialogue)) == []
    assert claim(dialogue, key="after-expiration").created


def test_different_dialogues_can_have_running_requests(dialogue):
    second = invoke(create_dialogue(ALICE))["dialogue_id"]

    async def parallel():
        return await asyncio.gather(
            store.claim_request(ALICE, dialogue, "a", "Первый", load_config()),
            store.claim_request(ALICE, second, "b", "Второй", load_config()),
        )

    results = invoke(parallel())
    assert all(item.created for item in results)

    with psycopg.connect(**connection_kwargs()) as connection:
        count = connection.execute(
            "SELECT count(*) FROM agent.requests WHERE state = 'running'"
        ).fetchone()[0]
    assert count == 2
