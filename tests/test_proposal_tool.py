import json

import httpx
import pytest

from domain.proposals import content_hash
from test_tools import forbidden, run_tool


DRAFT = {
    "service_id": "search",
    "subject": "Не находится файл",
    "description": "Поиск не находит report.csv",
    "priority": "P3",
}


def proposal():
    return {
        "proposal_id": "00000000-0000-0000-0000-000000000001",
        "version": 1,
        "content": DRAFT.copy(),
        "content_hash": content_hash(DRAFT),
        "status": "pending",
        "ticket_id": None,
    }


def test_prepare_tool_posts_validated_draft():
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert request.url.path == "/ticket-proposals"
        assert request.headers["Authorization"] == "Bearer test-only-token"
        assert json.loads(request.content) == DRAFT
        return httpx.Response(201, json=proposal())

    result = run_tool("prepare_ticket_proposal", DRAFT, handler)

    assert result == {"ok": True, "data": proposal()}
    assert len(calls) == 1
    assert result["data"]["ticket_id"] is None


@pytest.mark.parametrize("field,value", [
    ("user_id", "boris"),
    ("tenant_id", "borealis"),
    ("confirmed", True),
    ("confirmation_token", "pretend-consent"),
])
def test_model_cannot_supply_identity_or_confirmation(field, value):
    result = run_tool(
        "prepare_ticket_proposal",
        {**DRAFT, field: value},
        forbidden,
    )
    assert result["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("field,value", [
    ("content_hash", "0" * 64),
    ("content", {**DRAFT, "description": "Подменённый текст"}),
    ("ticket_id", "T-UNCONFIRMED"),
])
def test_invalid_proposal_response_is_rejected(field, value):
    def handler(request):
        return httpx.Response(201, json={**proposal(), field: value})

    result = run_tool("prepare_ticket_proposal", DRAFT, handler)

    assert result["error"]["code"] == "invalid_result"
    assert "data" not in result


@pytest.mark.parametrize("name", ["confirm_proposal", "confirm_ticket"])
def test_confirmation_is_not_available_as_model_tool(name):
    result = run_tool(name, {}, forbidden)
    assert result["error"]["code"] == "unknown_tool"


def test_revise_tool_uses_existing_id_and_invalidates_old_version():
    previous = proposal()

    def handler(request):
        assert request.method == 'PUT'
        assert request.url.path == '/ticket-proposals/' + previous['proposal_id']
        assert json.loads(request.content) == DRAFT
        return httpx.Response(200, json={**previous, 'version': 2})

    result = run_tool('revise_ticket_proposal', {**DRAFT, 'proposal_id': previous['proposal_id']}, handler)
    assert result['ok'] is True
    assert result['data']['version'] == 2


def test_revise_tool_cannot_choose_arbitrary_path():
    result = run_tool('revise_ticket_proposal', {**DRAFT, 'proposal_id': '../../account'}, forbidden)
    assert result['error']['code'] == 'invalid_arguments'
