import asyncio
import json
import os
from pathlib import Path
from time import perf_counter

import httpx

ROOT = Path(__file__).resolve().parents[1]


class ModelError(RuntimeError):
    def __init__(self, code, status_code=None):
        self.code = code
        self.status_code = status_code
        message = code
        if status_code is not None:
            message += f" (HTTP {status_code})"
        super().__init__(message)


def load_config(name="baseline"):
    if name not in {"baseline", "candidate"}:
        raise ValueError("Unknown configuration")
    return json.loads(
        (ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8")
    )


async def sse_frames(response):
    data = []
    frame_bytes = 0
    total_bytes = 0

    async for line in response.aiter_lines():
        size = len(line.encode("utf-8")) + 1
        frame_bytes += size
        total_bytes += size
        if frame_bytes > 65536 or total_bytes > 1048576:
            raise ModelError("model_stream_too_large")

        if line == "":
            if data:
                yield "\n".join(data)
            data = []
            frame_bytes = 0
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))

    if data:
        yield "\n".join(data)


def format_tools(tools):
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
                "strict": False,
            },
        }
        for tool in (tools or [])
    ]


def model_input_size(messages, tools=None):
    return len(json.dumps(
        {"messages": messages, "tools": format_tools(tools)},
        ensure_ascii=False,
    ).encode("utf-8"))


async def stream_chat(
    messages,
    *,
    client,
    tools=None,
    config=None,
    api_key=None,
    max_output_tokens=None,
):
    config = load_config() if config is None else config
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a nonempty list")

    limit = config["max_completion_tokens"]
    if max_output_tokens is not None:
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("Invalid output budget")
        limit = min(limit, max_output_tokens)
    if type(limit) is not int or not 1 <= limit <= 4096:
        raise ValueError("Invalid output limit")

    payload = {
        "model": config["model"],
        "reasoning_effort": config["reasoning_effort"],
        "messages": messages,
        "max_completion_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
    }
    if tools:
        payload["tools"] = format_tools(tools)
        payload["tool_choice"] = "auto"
        payload["parallel_tool_calls"] = config.get("parallel_tool_calls", False)

    input_bytes = model_input_size(messages, tools)
    if input_bytes > config["max_input_bytes"]:
        raise ValueError("Model input exceeds byte budget")

    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    if not key.strip():
        raise ModelError("model_key_missing")

    started = perf_counter()
    first_fragment_ms = None
    finish_reason = None
    usage = None
    actual_model = None

    try:
        async with asyncio.timeout(config["llm_timeout_seconds"]):
            async with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key.strip()}"},
                json=payload,
                timeout=config["llm_timeout_seconds"],
            ) as response:
                if response.status_code != 200:
                    raise ModelError("model_http_error", response.status_code)

                yield {
                    "type": "response_started",
                    "request_id": response.headers.get("x-request-id"),
                    "requested_model": config["model"],
                }

                async for frame in sse_frames(response):
                    if frame == "[DONE]":
                        if finish_reason is None:
                            raise ModelError("model_finish_missing")
                        if usage is None:
                            raise ModelError("model_usage_unavailable")
                        yield {
                            "type": "response_done",
                            "finish_reason": finish_reason,
                            "usage": usage,
                            "actual_model": actual_model,
                            "first_fragment_ms": first_fragment_ms,
                            "duration_ms": (perf_counter() - started) * 1000,
                        }
                        return

                    try:
                        chunk = json.loads(frame)
                    except ValueError:
                        raise ModelError("model_invalid_json") from None
                    if not isinstance(chunk, dict):
                        raise ModelError("model_invalid_chunk")
                    if "error" in chunk:
                        raise ModelError("model_stream_error")

                    if isinstance(chunk.get("model"), str):
                        actual_model = chunk["model"]

                    if chunk.get("usage") is not None:
                        usage = chunk["usage"]
                        if not isinstance(usage, dict) or any(
                            type(usage.get(field)) is not int
                            or usage[field] < 0
                            for field in ("prompt_tokens", "completion_tokens")
                        ):
                            raise ModelError("model_invalid_usage")

                    choices = chunk.get("choices", [])
                    if not isinstance(choices, list):
                        raise ModelError("model_invalid_choices")
                    for choice in choices:
                        if (
                            not isinstance(choice, dict)
                            or type(choice.get("index")) is not int
                            or choice["index"] != 0
                        ):
                            raise ModelError("model_invalid_choice")

                        delta = choice.get("delta", {})
                        if not isinstance(delta, dict):
                            raise ModelError("model_invalid_delta")
                        content = delta.get("content")
                        if content is not None and not isinstance(content, str):
                            raise ModelError("model_invalid_content")

                        if (
                            content or delta.get("tool_calls") or delta.get("refusal")
                        ) and first_fragment_ms is None:
                            first_fragment_ms = (perf_counter() - started) * 1000

                        reason = choice.get("finish_reason")
                        if reason is not None:
                            if reason not in {
                                "stop", "tool_calls", "length", "content_filter"
                            }:
                                raise ModelError("model_invalid_finish")
                            finish_reason = reason

                    yield {
                        "type": "chunk",
                        "data": chunk,
                        "elapsed_ms": (perf_counter() - started) * 1000,
                    }

                raise ModelError("model_stream_interrupted")
    except (TimeoutError, httpx.TimeoutException):
        raise ModelError("model_timeout") from None
    except httpx.RequestError:
        raise ModelError("model_network_error") from None
