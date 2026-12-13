import asyncio
import json

import httpx
import pytest

from app.llm import ModelError, load_config, stream_chat


MODEL = "gpt-5.4-mini-2026-03-17"
USAGE = {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14}


def chunk(delta, finish=None):
    return {
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def encode(frames, done=True):
    text = "".join(
        "data: " + json.dumps(frame, ensure_ascii=False) + "\n\n"
        for frame in frames
    )
    if done:
        text += "data: [DONE]\n\n"
    return text.encode("utf-8")


def valid_frames():
    return [
        chunk({"role": "assistant"}),
        chunk({"content": "Го"}),
        chunk({"content": "тово"}),
        chunk({}, "stop"),
        {"model": MODEL, "choices": [], "usage": USAGE},
    ]


def consume(handler, *, config=None, tools=None, api_key="test-only-key"):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as client:
            return [
                event
                async for event in stream_chat(
                    [{"role": "user", "content": "Привет"}],
                    client=client,
                    tools=tools,
                    config=config,
                    api_key=api_key,
                )
            ]
    return asyncio.run(run())


def test_text_stream_reports_usage_and_completion():
    def handler(request):
        return httpx.Response(
            200,
            headers={"x-request-id": "test-request"},
            content=encode(valid_frames()),
        )

    events = consume(handler)
    text = "".join(
        choice["delta"].get("content", "")
        for event in events if event["type"] == "chunk"
        for choice in event["data"].get("choices", [])
    )
    assert text == "Готово"
    assert events[0]["request_id"] == "test-request"
    assert events[-1]["type"] == "response_done"
    assert events[-1]["usage"] == USAGE
    assert events[-1]["finish_reason"] == "stop"
    assert events[-1]["duration_ms"] >= events[-1]["first_fragment_ms"] >= 0


@pytest.mark.parametrize("status", [429, 503])
def test_http_errors_are_controlled(status):
    def handler(request):
        return httpx.Response(status, json={"error": "Internal details"})

    with pytest.raises(ModelError) as error:
        consume(handler)
    assert error.value.code == "model_http_error"
    assert error.value.status_code == status


def test_invalid_json_is_rejected():
    with pytest.raises(ModelError, match="model_invalid_json"):
        consume(lambda request: httpx.Response(
            200, content=b"data: not-json\n\n"
        ))


def test_stream_without_done_is_incomplete():
    with pytest.raises(ModelError, match="model_stream_interrupted"):
        consume(lambda request: httpx.Response(
            200, content=encode(valid_frames(), done=False)
        ))


def test_usage_is_required():
    frames = [chunk({"content": "Ответ"}), chunk({}, "stop")]
    with pytest.raises(ModelError, match="model_usage_unavailable"):
        consume(lambda request: httpx.Response(200, content=encode(frames)))


def test_native_tool_format_and_fragments_are_preserved():
    tools = [{
        "name": "get_account",
        "description": "Получить аккаунт",
        "parameters": {"type": "object", "properties": {}},
        "result_schema": {"type": "object"},
    }]

    def handler(request):
        payload = json.loads(request.content)
        function = payload["tools"][0]["function"]
        assert function["name"] == "get_account"
        assert function["strict"] is False
        assert "result_schema" not in function
        assert payload["parallel_tool_calls"] is False
        return httpx.Response(200, content=encode([
            chunk({"tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "get_account", "arguments": "{"},
            }]}),
            chunk({"tool_calls": [{
                "index": 0, "function": {"arguments": "}"},
            }]}),
            chunk({}, "tool_calls"),
            {"choices": [], "usage": USAGE},
        ]))

    events = consume(handler, tools=tools)
    assert events[-1]["finish_reason"] == "tool_calls"
    fragments = [
        call["function"]["arguments"]
        for event in events if event["type"] == "chunk"
        for choice in event["data"].get("choices", [])
        for call in choice["delta"].get("tool_calls", [])
    ]
    assert "".join(fragments) == "{}"


def test_input_limit_prevents_network_call():
    config = load_config()
    config["max_input_bytes"] = 1

    def forbidden(request):
        pytest.fail("Oversized input must not reach provider")

    with pytest.raises(ValueError, match="byte budget"):
        consume(forbidden, config=config)


def test_deadline_closes_http_stream():
    class SlowStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            await asyncio.sleep(1)
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            self.closed = True

    stream = SlowStream()
    config = load_config()
    config["llm_timeout_seconds"] = 0.02

    with pytest.raises(ModelError, match="model_timeout"):
        consume(
            lambda request: httpx.Response(200, stream=stream),
            config=config,
        )
    assert stream.closed


def test_empty_key_prevents_network_call():
    def forbidden(request):
        pytest.fail("Missing key must not reach provider")

    with pytest.raises(ModelError, match="model_key_missing"):
        consume(forbidden, api_key="")


def test_candidate_enables_parallel_tool_planning():
    tools = [{'name': 'get_account', 'description': 'Account', 'parameters': {'type': 'object'}}]

    def handler(request):
        assert json.loads(request.content)['parallel_tool_calls'] is True
        return httpx.Response(200, content=encode(valid_frames()))

    assert consume(handler, config=load_config('candidate'), tools=tools)[-1]['type'] == 'response_done'
