import asyncio
import json

import httpx
import pytest

from app.auth import AuthContext, Principal
from app.tools import execute_tool


CONTEXT = AuthContext(
    principal=Principal(user_id="alice", tenant_id="aurora", role="user"),
    token="test-only-token",
)
ACCOUNT = {
    "tenant_id": "aurora", "name": "Aurora", "plan": "Team", "region": "eu",
    "storage_used_gib": 480, "storage_limit_gib": 500,
}
STATUS = {
    "service_id": "upload", "region": "eu", "status": "degraded",
    "incident_id": "INC-17", "description": "Увеличено время загрузки.",
}
TICKET = {
    "ticket_id": "T100", "user_id": "alice", "tenant_id": "aurora",
    "service_id": "upload", "subject": "Загрузка",
    "description": "Проверить загрузку.", "priority": "P2", "status": "open",
}


def run_tool(name, arguments, handler, context=CONTEXT):
    async def run():
        async with httpx.AsyncClient(
            base_url="http://domain",
            transport=httpx.MockTransport(handler),
        ) as client:
            return await execute_tool(
                name, arguments, context=context, client=client,
            )
    return asyncio.run(run())


def forbidden(request):
    pytest.fail("Rejected tool call must not reach network")


@pytest.mark.parametrize("name,arguments,path,body", [
    ("get_account", {}, "/account", ACCOUNT),
    (
        "get_service_status", {"service_id": "upload"},
        "/services/upload/status", STATUS,
    ),
    ("get_ticket", {"ticket_id": "T100"}, "/tickets/T100", TICKET),
])
def test_http_tools_use_fixed_paths_and_authenticated_token(
    name, arguments, path, body
):
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == path
        assert request.headers["Authorization"] == "Bearer test-only-token"
        return httpx.Response(200, json=body)

    result = run_tool(name, arguments, handler)
    assert result == {"ok": True, "data": body}


@pytest.mark.parametrize("name", ["shell", "create_ticket"])
def test_unknown_tools_are_rejected(name):
    result = run_tool(name, {}, forbidden)
    assert result["error"]["code"] == "unknown_tool"


@pytest.mark.parametrize("name,arguments", [
    ("get_account", {"tenant_id": "borealis"}),
    ("get_service_status", {"service_id": "unknown"}),
    ("get_ticket", {"ticket_id": "../../account"}),
])
def test_invalid_arguments_never_reach_network(name, arguments):
    result = run_tool(name, arguments, forbidden)
    assert result["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("status", [404, 500])
def test_http_errors_do_not_expose_response_body(status):
    def handler(request):
        return httpx.Response(status, json={"detail": "PRIVATE-DIAGNOSTIC"})

    result = run_tool("get_account", {}, handler)
    assert result["ok"] is False
    assert "PRIVATE-DIAGNOSTIC" not in json.dumps(result)


@pytest.mark.parametrize("changes", [
    {"tenant_id": "borealis"},
    {"user_id": "anton"},
])
def test_foreign_ticket_is_rejected_even_if_upstream_returns_it(changes):
    def handler(request):
        return httpx.Response(200, json={**TICKET, **changes})

    result = run_tool("get_ticket", {"ticket_id": "T100"}, handler)
    assert result["error"]["code"] == "tool_access_denied"
    assert "data" not in result


def test_operator_can_read_other_user_ticket_in_same_tenant():
    context = AuthContext(
        principal=Principal(
            user_id="olga", tenant_id="aurora", role="operator",
        ),
        token="test-operator-token",
    )

    def handler(request):
        return httpx.Response(200, json=TICKET)

    result = run_tool(
        "get_ticket", {"ticket_id": "T100"}, handler, context=context,
    )
    assert result["ok"] is True


def test_foreign_account_is_rejected():
    def handler(request):
        return httpx.Response(
            200, json={**ACCOUNT, "tenant_id": "borealis"},
        )

    result = run_tool("get_account", {}, handler)
    assert result["error"]["code"] == "tool_access_denied"


def test_invalid_result_is_controlled():
    def handler(request):
        return httpx.Response(200, json={"unexpected": "PRIVATE-DIAGNOSTIC"})

    result = run_tool("get_account", {}, handler)
    assert result["error"]["code"] == "invalid_result"
    assert "PRIVATE-DIAGNOSTIC" not in json.dumps(result)


def test_tool_timeout_is_controlled():
    def handler(request):
        raise httpx.ReadTimeout("Internal details", request=request)

    result = run_tool("get_account", {}, handler)
    assert result["error"]["code"] == "tool_timeout"
