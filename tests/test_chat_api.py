import asyncio
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import app.chat_api as chat_api_module
from app.auth import AuthContext, Principal, authenticate
from app.llm import load_config
from app.main import app as agent_app
from app.storage.bootstrap import initialize
from app.storage import requests as store

ALICE = Principal(user_id="alice", tenant_id="aurora", role="user")
TOKEN = "test-private-token"


def decode(response):
    text = response if isinstance(response, str) else response.text
    return [json.loads(line[5:].strip()) for line in text.splitlines() if line.startswith("data:")]


def ask(api, dialogue_id, question="Лимиты?", key=None, **extra):
    return api.post(
        "/chat/stream",
        json={"dialogue_id": dialogue_id, "question": question, **extra},
        headers={"Idempotency-Key": key or str(uuid4())},
    )


@pytest.fixture
def web(client, monkeypatch):
    initialize()
    calls = []
    current = {"principal": ALICE}

    async def fake_agent(question, **kwargs):
        calls.append((question, kwargs["context"].principal, kwargs.get("prior_messages")))
        yield {"type": "model_started", "purpose": "plan"}
        yield {
            "type": "model_completed",
            "message": {"content": "SECRET_TRACE " + TOKEN + " sk-fakeabcdefghijklmnopqr"},
        }
        yield {
            "type": "tool_started", "name": "search_knowledge",
            "arguments": {"private": "SECRET_TRACE"},
        }
        yield {
            "type": "tool_completed", "name": "search_knowledge",
            "result": {"ok": True, "data": "SECRET_TRACE"},
        }
        yield {"type": "text_delta", "text": "Ответ "}
        yield {"type": "text_delta", "text": "с источником."}
        yield {"type": "completed", "stats": {}}

    def identity():
        return AuthContext(principal=current["principal"], token=TOKEN)

    monkeypatch.setattr(chat_api_module, "run_agent", fake_agent)
    agent_app.dependency_overrides[authenticate] = identity
    try:
        with TestClient(agent_app) as api:
            created = api.post("/dialogues", json={"title": "Тест"})
            assert created.status_code == 201
            yield api, calls, created.json()["dialogue_id"], current
    finally:
        agent_app.dependency_overrides.pop(authenticate, None)


def test_chat_streams_text_and_persists_before_completion(web):
    api, calls, dialogue_id, _ = web
    response = ask(api, dialogue_id, "  Лимиты?  ")
    events = decode(response)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert events[0]["type"] == "request_started"
    assert events[-1]["type"] == "completed"
    request_id = events[0]["request_id"]
    assert request_id == response.headers["x-request-id"]
    answer = "".join(event["text"] for event in events if event["type"] == "text_delta")
    assert answer == "Ответ с источником."
    assert calls[0][0] == "Лимиты?"
    assert calls[0][1].tenant_id == "aurora"
    state = api.get(f"/requests/{request_id}").json()
    assert state["state"] == "completed"
    assert state["answer"] == answer


def test_internal_trace_and_credentials_are_not_sent_or_stored_in_trace(web):
    api, _, dialogue_id, _ = web
    response = ask(api, dialogue_id)
    assert "SECRET_TRACE" not in response.text
    assert TOKEN not in response.text
    request_id = response.headers["x-request-id"]
    trace = api.get(f"/requests/{request_id}/events").text
    assert "SECRET_TRACE" in trace
    assert TOKEN not in trace
    assert "sk-fakeabcdefghijklmnopqr" not in trace
    assert "[REDACTED]" in trace


def test_client_cannot_set_identity(web):
    api, calls, dialogue_id, _ = web
    assert ask(api, dialogue_id, tenant_id="borealis").status_code == 422
    assert calls == []


def test_missing_authentication_is_rejected(web):
    api, calls, dialogue_id, _ = web
    agent_app.dependency_overrides.pop(authenticate)
    assert ask(api, dialogue_id).status_code == 401
    assert calls == []


def test_unexpected_error_is_persisted_without_internal_details(web, monkeypatch):
    api, _, dialogue_id, _ = web

    async def broken(*args, **kwargs):
        raise RuntimeError("SECRET_TRACE")
        yield

    monkeypatch.setattr(chat_api_module, "run_agent", broken)
    response = ask(api, dialogue_id)
    events = decode(response)
    assert events[-1]["code"] == "internal_error"
    assert "SECRET_TRACE" not in json.dumps(events)
    state = api.get(f"/requests/{response.headers['x-request-id']}").json()
    assert state["state"] == "failed"
    assert state["error_code"] == "internal_error"


def test_slot_is_released_after_error(web, monkeypatch):
    api, _, dialogue_id, _ = web
    agent_app.state.agent_slots = asyncio.Semaphore(1)
    agent_app.state.agent_config["request_timeout_seconds"] = 2
    attempts = []

    async def sometimes_broken(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("Test failure")
        yield {"type": "text_delta", "text": "Ответ"}
        yield {"type": "completed", "stats": {}}

    monkeypatch.setattr(chat_api_module, "run_agent", sometimes_broken)
    first = decode(ask(api, dialogue_id, "Первый"))
    second = decode(ask(api, dialogue_id, "Второй"))
    assert first[-1]["code"] == "internal_error"
    assert second[-1]["type"] == "completed"


def test_waiting_for_capacity_has_persisted_deadline(web):
    api, calls, dialogue_id, _ = web
    agent_app.state.agent_slots = asyncio.Semaphore(0)
    agent_app.state.agent_config["request_timeout_seconds"] = 1
    response = ask(api, dialogue_id)
    assert decode(response)[-1]["code"] == "queue_timeout"
    state = api.get(f"/requests/{response.headers['x-request-id']}").json()
    assert state["state"] == "failed"
    assert state["error_code"] == "queue_timeout"
    assert calls == []


def test_completed_replay_uses_original_configuration_without_generation(web):
    api, calls, dialogue_id, _ = web
    first = ask(api, dialogue_id, key="repeat-1")
    original_version = decode(first)[0]["config_version"]
    agent_app.state.agent_config = {
        **agent_app.state.agent_config, "config_version": "changed-version",
    }
    second = ask(api, dialogue_id, key="repeat-1")
    assert len(calls) == 1
    assert first.headers["x-request-id"] == second.headers["x-request-id"]
    assert decode(second)[0]["config_version"] == original_version
    assert decode(second)[-1]["replayed"] is True
    assert decode(second)[-1]["stats"]["llm_calls"] == 0
    assert len(api.get(f"/dialogues/{dialogue_id}/messages").json()["messages"]) == 2


def test_same_key_with_changed_payload_is_conflict(web):
    api, calls, dialogue_id, _ = web
    assert ask(api, dialogue_id, key="conflict-1").status_code == 200
    assert ask(api, dialogue_id, question="Другой вопрос", key="conflict-1").status_code == 409
    assert len(calls) == 1


def test_running_same_key_returns_request_identifier(web):
    api, calls, dialogue_id, _ = web
    claim = asyncio.run(store.claim_request(ALICE, dialogue_id, "busy", "Лимиты?", load_config()))
    response = ask(api, dialogue_id, key="busy")
    assert response.status_code == 409
    assert response.headers["x-request-id"] == str(claim.request["request_id"])
    assert calls == []


def test_second_key_in_running_dialogue_is_conflict(web):
    api, calls, dialogue_id, _ = web
    asyncio.run(store.claim_request(ALICE, dialogue_id, "busy", "Лимиты?", load_config()))
    assert ask(api, dialogue_id, key="different").status_code == 409
    assert calls == []


def test_next_turn_receives_only_completed_history(web):
    api, calls, dialogue_id, _ = web
    assert decode(ask(api, dialogue_id, question="Первый"))[-1]["type"] == "completed"
    assert decode(ask(api, dialogue_id, question="Второй"))[-1]["type"] == "completed"
    assert calls[0][2] == []
    assert calls[1][2] == [
        {"role": "user", "content": "Первый"},
        {"role": "assistant", "content": "Ответ с источником."},
    ]


def test_failed_replay_does_not_restart_generation(web, monkeypatch):
    api, _, dialogue_id, _ = web
    attempts = []

    async def broken(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("Test failure")
        yield

    monkeypatch.setattr(chat_api_module, "run_agent", broken)
    first = ask(api, dialogue_id, key="failed-1")
    second = ask(api, dialogue_id, key="failed-1")
    assert len(attempts) == 1
    assert first.headers["x-request-id"] == second.headers["x-request-id"]
    assert decode(second)[-1]["type"] == "error"
    assert decode(second)[-1]["replayed"] is True
    assert api.get(f"/dialogues/{dialogue_id}/messages").json()["messages"] == []


@pytest.mark.parametrize("principal", [
    Principal(user_id="anton", tenant_id="aurora", role="user"),
    Principal(user_id="olga", tenant_id="aurora", role="operator"),
    Principal(user_id="boris", tenant_id="borealis", role="user"),
])
def test_other_users_cannot_read_request_or_trace(web, principal):
    api, _, dialogue_id, current = web
    response = ask(api, dialogue_id)
    request_id = response.headers["x-request-id"]
    current["principal"] = principal
    assert api.get(f"/requests/{request_id}").status_code == 404
    assert api.get(f"/requests/{request_id}/events").status_code == 404
    assert ask(api, dialogue_id).status_code == 404


def test_client_disconnect_persists_cancellation_and_partial_text(web, monkeypatch):
    api, _, dialogue_id, _ = web

    async def blocked(*args, **kwargs):
        yield {"type": "text_delta", "text": "Незавершённый текст"}
        await asyncio.Event().wait()

    monkeypatch.setattr(chat_api_module, "run_agent", blocked)

    async def disconnecting_request():
        disconnected = asyncio.Event()
        body_sent = False
        response_headers = {}
        body = json.dumps({"dialogue_id": dialogue_id, "question": "Прервать"}).encode()

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                response_headers.update({key.decode(): value.decode() for key, value in message["headers"]})
            if message["type"] == "http.response.body" and b"event: text_delta" in message.get("body", b""):
                disconnected.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.0"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/chat/stream", "raw_path": b"/chat/stream", "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"idempotency-key", b"disconnect-1")],
            "client": ("127.0.0.1", 12345), "server": ("testserver", 80), "state": {},
        }
        async with asyncio.timeout(5):
            await agent_app(scope, receive, send)
        assert disconnected.is_set()
        return response_headers["x-request-id"]

    request_id = asyncio.run(disconnecting_request())
    state = api.get(f"/requests/{request_id}").json()
    assert state["state"] == "cancelled"
    assert state["answer"] == "Незавершённый текст"
    assert api.get(f"/dialogues/{dialogue_id}/messages").json()["messages"] == []
    import os
    from pathlib import Path

    export = os.environ.get("NIMBUS_TRACE_EXPORT_DIR")
    if export:
        destination = Path(export)
        destination.mkdir(parents=True, exist_ok=True)
        trace = api.get(f"/requests/{request_id}/events").json()
        (destination / "cancellation.json").write_text(json.dumps({
            "origin": "controlled offline ASGI disconnect; agent mocked, no paid LLM",
            "request": state, "events": trace["events"], "history": [],
            "observed": {"client_disconnected": True, "partial_answer_persisted": True,
                         "completed_history_turns": 0},
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

