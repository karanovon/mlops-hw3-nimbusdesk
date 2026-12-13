import httpx
import pytest
from fastapi.testclient import TestClient

from app.auth import domain_client
from app.main import app


ALICE = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
HEADERS = {"Authorization": "Bearer test-only-key"}


@pytest.fixture
def agent():
    state = {"status": 200, "body": ALICE.copy(), "failure": None}
    requests = []

    def handler(request):
        requests.append(request)
        if state["failure"] == "timeout":
            raise httpx.ReadTimeout("Test timeout", request=request)
        if state["failure"] == "network":
            raise httpx.ConnectError("Test failure", request=request)
        return httpx.Response(state["status"], json=state["body"])

    async def fake_client():
        async with httpx.AsyncClient(
            base_url="http://domain",
            transport=httpx.MockTransport(handler),
        ) as client:
            yield client

    app.dependency_overrides[domain_client] = fake_client
    try:
        with TestClient(app) as client:
            yield client, state, requests
    finally:
        app.dependency_overrides.pop(domain_client, None)


def test_missing_token_does_not_call_identity_service(agent):
    client, _, requests = agent
    response = client.get("/me")
    assert response.status_code == 401
    assert requests == []


def test_authenticated_identity_contains_no_token(agent):
    client, _, requests = agent
    response = client.get("/me", headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == ALICE
    assert "test-only-key" not in response.text
    assert len(requests) == 1
    assert requests[0].url.path == "/me"
    assert requests[0].headers["Authorization"] == HEADERS["Authorization"]


def test_query_parameters_cannot_override_identity(agent):
    client, _, _ = agent
    response = client.get(
        "/me?user_id=boris&tenant_id=borealis&role=operator",
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert response.json() == ALICE


@pytest.mark.parametrize("upstream,expected", [
    (401, 401),
    (403, 403),
    (429, 503),
    (500, 502),
])
def test_upstream_errors_are_controlled(agent, upstream, expected):
    client, state, _ = agent
    state["status"] = upstream
    state["body"] = {"detail": "Internal diagnostic information"}

    response = client.get("/me", headers=HEADERS)

    assert response.status_code == expected
    assert "Internal diagnostic information" not in response.text


@pytest.mark.parametrize("body", [
    {"user_id": "alice", "tenant_id": "aurora", "role": "admin"},
    {"user_id": "alice", "role": "user"},
])
def test_invalid_identity_is_rejected(agent, body):
    client, state, _ = agent
    state["body"] = body
    assert client.get("/me", headers=HEADERS).status_code == 502


@pytest.mark.parametrize("failure,expected", [
    ("timeout", 504),
    ("network", 503),
])
def test_identity_connection_failures(agent, failure, expected):
    client, state, _ = agent
    state["failure"] = failure
    assert client.get("/me", headers=HEADERS).status_code == expected
