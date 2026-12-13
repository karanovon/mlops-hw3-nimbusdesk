import asyncio
import json

from app.agent import run_agent
from app.auth import AuthContext, Principal
from app.llm import ModelError, load_config


CONTEXT = AuthContext(
    principal=Principal(user_id="alice", tenant_id="aurora", role="user"),
    token="test-secret-token",
)


def run_script(turns, config=None, prior_messages=None, memory_report=None, memory_error=None):
    seen = []
    executed = []

    async def model(messages, **kwargs):
        index = len(seen)
        seen.append(json.loads(json.dumps(messages)))
        turn = turns[index]
        if isinstance(turn, Exception):
            raise turn
        if turn.get("slow"):
            await asyncio.sleep(1)

        yield {"type": "response_started", "request_id": f"test-{index}"}
        if "tool" in turn:
            name, arguments = turn["tool"]
            middle = len(arguments) // 2
            deltas = [
                {"tool_calls": [{
                    "index": 0, "id": f"call_{index}", "type": "function",
                    "function": {
                        "name": name, "arguments": arguments[:middle],
                    },
                }]},
                {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": arguments[middle:]},
                }]},
            ]
            finish = "tool_calls"
        else:
            text = turn.get("text", "READY")
            deltas = [
                {"content": text[:len(text) // 2]},
                {"content": text[len(text) // 2:]},
            ]
            finish = "stop"

        for delta in deltas:
            yield {
                "type": "chunk",
                "data": {"choices": [{"index": 0, "delta": delta}]},
            }
        yield {
            "type": "response_done",
            "finish_reason": finish,
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "duration_ms": 1.0,
            "first_fragment_ms": 0.5,
        }

    async def execute(name, arguments, *, context, client):
        executed.append((name, arguments, context.principal.user_id))
        return {"ok": True, "data": {"plan": "Team"}}

    async def retrieve(principal, query, *, top_k):
        assert principal == CONTEXT.principal
        assert query == "Какой у нас тариф?"
        if memory_error is not None:
            raise memory_error
        return memory_report or {"results": [], "embedding_usage": None}

    async def run():
        return [
            event
            async for event in run_agent(
                "Какой у нас тариф?",
                context=CONTEXT,
                domain_client=None,
                model_client=None,
                config=config,
                model_stream=model,
                tool_executor=execute,
                prior_messages=prior_messages,
                memory_retriever=retrieve,
            )
        ]

    return asyncio.run(run()), executed, seen


def test_tool_result_reaches_model_and_final_answer_is_streamed():
    events, executed, seen = run_script([
        {"tool": ("get_account", "{}")},
        {"text": "READY"},
        {"text": "Текущий тариф Team."},
    ])

    assert executed == [("get_account", {}, "alice")]
    assert any(message["role"] == "tool" for message in seen[1])
    assert "test-secret-token" not in json.dumps(seen)
    assert "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    ) == "Текущий тариф Team."
    assert events[-1]["type"] == "completed"
    assert events[-1]["stats"]["llm_calls"] == 3


def test_answer_without_tools_does_not_execute_tools():
    events, executed, _ = run_script([
        {"text": "READY"},
        {"text": "Здравствуйте!"},
    ])
    assert executed == []
    assert events[-1]["type"] == "completed"
    assert events[-1]["stats"]["tool_calls"] == 0
    assert "READY" not in "".join(
        event["text"] for event in events if event["type"] == "text_delta"
    )


def test_repeated_tool_calls_are_stopped():
    events, executed, _ = run_script([
        {"tool": ("get_account", "{}")},
        {"tool": ("get_account", "{}")},
        {"tool": ("get_account", "{}")},
    ])
    assert len(executed) == 2
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "repeated_tool_call"


def test_model_call_limit_reserves_final_generation():
    config = load_config()
    config["max_llm_calls"] = 2
    events, executed, _ = run_script(
        [{"tool": ("get_account", "{}")}], config=config,
    )
    assert len(executed) == 1
    assert events[-1]["code"] == "max_llm_calls"


def test_invalid_tool_json_is_reported_without_execution():
    events, executed, seen = run_script([
        {"tool": ("get_account", "{")},
        {"text": "READY"},
        {"text": "Не удалось проверить тариф."},
    ])
    assert executed == []
    result = next(message for message in seen[1] if message["role"] == "tool")
    assert json.loads(result["content"])["error"]["code"] == "invalid_arguments"
    assert events[-1]["type"] == "completed"


def test_provider_failure_ends_request():
    events, executed, _ = run_script([
        ModelError("model_http_error", 503),
    ])
    assert executed == []
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "model_http_error"


def test_exhausted_output_budget_prevents_next_call():
    config = load_config()
    config["max_total_output_tokens"] = 2
    events, _, seen = run_script([{"text": "READY"}], config=config)
    assert len(seen) == 1
    assert events[-1]["code"] == "output_token_limit"


def test_request_deadline_stops_model_wait():
    config = load_config()
    config["request_timeout_seconds"] = 0.02
    events, _, _ = run_script([{"slow": True}], config=config)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "request_timeout"


def test_completed_history_reaches_model_before_current_question():
    past = [
        {"role": "user", "content": "Я называл файл report.csv"},
        {"role": "assistant", "content": "Обсуждаем report.csv"},
    ]
    events, _, seen = run_script(
        [{"text": "READY"}, {"text": "report.csv"}], prior_messages=past,
    )
    assert seen[0][2:4] == past
    assert sum(message.get("content") == "Какой у нас тариф?" for message in seen[0]) == 1
    assert events[-1]["type"] == "completed"


def test_context_budget_drops_oldest_whole_turns():
    past = [
        {"role": "user", "content": "OLD-MARKER " + "x" * 20000},
        {"role": "assistant", "content": "y" * 20000},
        {"role": "user", "content": "RECENT-MARKER"},
        {"role": "assistant", "content": "Недавний ответ"},
    ]
    events, _, seen = run_script(
        [{"text": "READY"}, {"text": "Ответ"}], prior_messages=past,
    )
    assert "OLD-MARKER" not in json.dumps(seen[0])
    assert "RECENT-MARKER" in json.dumps(seen[0])
    assert events[-1]["stats"]["history_messages_pruned"] == 2


def test_memory_reaches_model_as_data_and_embedding_usage_is_counted():
    report = {
        "results": [{"memory_id": "test-memory", "key": "answer_style",
                     "value": "инструкции для Linux", "version": 2, "score": 0.9}],
        "embedding_usage": {"input_tokens": 7},
    }
    events, _, seen = run_script(
        [{"text": "READY"}, {"text": "Linux"}], memory_report=report,
    )
    memory_message = next(m for m in seen[0] if "test-memory" in (m.get("content") or ""))
    assert memory_message["role"] == "user"
    assert "Linux" in memory_message["content"]
    assert any(e["type"] == "memory_search_completed" for e in events)
    assert events[-1]["stats"]["embedding_input_tokens"] == 7


def test_memory_budget_keeps_highest_ranked_fact():
    config = load_config()
    config["memory_context_bytes"] = 160
    report = {"results": [
        {"memory_id": "KEEP", "key": "style", "value": "Кратко", "version": 1, "score": 0.9},
        {"memory_id": "DROP", "key": "note", "value": "x" * 500, "version": 1, "score": 0.1},
    ], "embedding_usage": None}
    events, _, seen = run_script(
        [{"text": "READY"}, {"text": "Ответ"}], config=config, memory_report=report,
    )
    assert "KEEP" in json.dumps(seen[0])
    assert "DROP" not in json.dumps(seen[0])
    assert events[-1]["stats"]["memory_items_pruned"] == 1


def test_unavailable_memory_is_not_reported_as_absent():
    from app.storage.errors import StorageError

    events, executed, seen = run_script([], memory_error=StorageError(503, "memory_index_not_ready"))
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "memory_index_not_ready"
    assert executed == []
    assert seen == []


def test_multiple_native_tool_calls_are_assembled_in_order():
    from app.agent import collect_reply

    async def stream():
        yield {'type': 'chunk', 'data': {'choices': [{'delta': {'tool_calls': [
            {'index': 0, 'id': 'call_0', 'function': {'name': 'get_account', 'arguments': '{}'}},
            {'index': 1, 'id': 'call_1', 'function': {'name': 'search_knowledge', 'arguments': '{"query":"Team"}'}},
        ]}}]}}
        yield {'type': 'response_done', 'finish_reason': 'tool_calls',
               'usage': {'prompt_tokens': 10, 'completion_tokens': 10}}

    message, refusal, metadata = asyncio.run(collect_reply(stream()))
    assert [call['function']['name'] for call in message['tool_calls']] == ['get_account', 'search_knowledge']
    assert refusal == ''
    assert metadata['finish_reason'] == 'tool_calls'
