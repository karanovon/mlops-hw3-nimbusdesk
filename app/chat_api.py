import asyncio
import json
import logging
import os
from contextlib import aclosing, asynccontextmanager
from typing import Annotated
from uuid import UUID

import anyio
import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.metrics import estimate_cost
from app.agent import run_agent
from app.auth import AuthContext, authenticate
from app.dialogue_api import storage_call
from app.llm import load_config
from app.privacy import redact
from app.storage.dialogues import get_history
from app.storage import requests as store

logger = logging.getLogger(__name__)
router = APIRouter()


@asynccontextmanager
async def lifespan(app):
    app.state.agent_config = load_config(os.environ.get("AGENT_CONFIG", "baseline"))
    app.state.agent_slots = asyncio.Semaphore(app.state.agent_config["max_concurrency"])
    yield


class ArrivalMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope.setdefault("state", {})["received_at"] = asyncio.get_running_loop().time()
        await self.app(scope, receive, send)


class ClosingStreamingResponse(StreamingResponse):
    def __init__(self, *args, on_close=None, cleanup_timeout=6, **kwargs):
        super().__init__(*args, **kwargs)
        self.on_close = on_close
        self.cleanup_timeout = cleanup_timeout

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Also covers a failed send while the generator is suspended at yield.
            with anyio.move_on_after(self.cleanup_timeout, shield=True):
                try:
                    close = getattr(self.body_iterator, "aclose", None)
                    if close is not None:
                        await close()
                finally:
                    if self.on_close is not None:
                        await self.on_close()


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    dialogue_id: UUID = Field(strict=False)
    question: str = Field(min_length=1, max_length=3000)


def encode_event(event):
    data = json.dumps(event, ensure_ascii=False, allow_nan=False)
    return f"event: {event['type']}\ndata: {data}\n\n"


def public_event(event, request_id):
    kind = event["type"]
    if kind == "model_started":
        return {
            "type": "status", "request_id": request_id,
            "stage": "thinking", "purpose": event["purpose"],
        }
    if kind == "tool_started":
        return {"type": kind, "request_id": request_id, "name": event["name"]}
    if kind == "tool_completed":
        return {
            "type": kind, "request_id": request_id,
            "name": event["name"], "ok": event["result"].get("ok", False),
        }
    if kind in {"text_delta", "proposal"}:
        return {**event, "request_id": request_id}
    return None


def zero_stats():
    return {
        "llm_calls": 0, "tool_calls": 0, "input_tokens": 0,
        "output_tokens": 0, "cached_input_tokens": 0,
        "embedding_input_tokens": 0, "model_calls_with_usage": 0,
    }


@router.post("/chat/stream")
async def chat(
    body: ChatInput,
    request: Request,
    idempotency_key: Annotated[str, Header(
        alias="Idempotency-Key", min_length=1, max_length=128,
        pattern=r"^[A-Za-z0-9._:-]+$",
    )],
    context: AuthContext = Depends(authenticate),
) -> StreamingResponse:
    clock = asyncio.get_running_loop()
    started = request.state.received_at
    current_config = request.app.state.agent_config
    try:
        async with asyncio.timeout_at(started + current_config["request_timeout_seconds"]):
            claim = await storage_call(store.claim_request(
                context.principal, body.dialogue_id, idempotency_key,
                body.question, current_config,
                remaining_seconds=current_config["request_timeout_seconds"] - (clock.time() - started),
            ))
    except TimeoutError:
        raise HTTPException(408, detail="request_timeout") from None
    row = claim.request
    request_id = str(row["request_id"])
    dialogue_id = str(row["dialogue_id"])
    config = row["configuration"]
    headers = {
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        "X-Request-ID": request_id, "X-Dialogue-ID": dialogue_id,
    }

    def opening(replayed):
        return {
            "type": "request_started", "request_id": request_id,
            "dialogue_id": dialogue_id, "replayed": replayed,
            "config_version": row["config_version"],
        }

    if not claim.created:
        if row["state"] == "running":
            raise HTTPException(409, detail="request_in_progress", headers=headers)

        async def replay():
            yield encode_event(opening(True))
            if row["state"] != "completed":
                yield encode_event({
                    "type": "error", "request_id": request_id,
                    "code": row["error_code"], "replayed": True,
                    "message": "Прежняя попытка завершилась без ответа. Для новой генерации нужен новый ключ запроса.",
                })
                return
            for proposal in (row.get("response") or {}).get("proposals", []):
                yield encode_event({**proposal, "type": "proposal", "request_id": request_id})
            first_text_ms = (clock.time() - started) * 1000
            yield encode_event({"type": "text_delta", "text": row["answer"], "request_id": request_id})
            yield encode_event({
                "type": "completed", "request_id": request_id,
                "dialogue_id": dialogue_id, "replayed": True,
                "config_version": row["config_version"],
                "stats": zero_stats(), "original_metrics": row["metrics"],
                "first_text_ms": first_text_ms,
                "duration_ms": (clock.time() - started) * 1000,
            })

        return ClosingStreamingResponse(replay(), media_type="text/event-stream", headers=headers)

    slots = request.app.state.agent_slots
    cleanup_timeout = config.get("cleanup_timeout_seconds", 5)
    trace = []
    answer = []
    proposals = []
    first_text_ms = None
    finalized = False
    persist_attempted = False
    agent_started = False
    stored = None
    secrets = (context.token, os.environ.get("OPENAI_API_KEY", ""))

    def record(event):
        if event["type"] == "text_delta":
            return
        payload = dict(event)
        if payload['type'] == 'model_started':
            payload.update(model=config['model'], prompt_version=config['prompt_version'],
                           generation_parameters={key: config.get(key) for key in (
                               'reasoning_effort', 'max_completion_tokens', 'parallel_tool_calls')},
                           attempt=1)
            payload["generation_parameters"]["max_completion_tokens"] = event.get("max_output_tokens", config["max_completion_tokens"])
        if payload['type'] == 'model_completed' and 'usage' in payload.get('metadata', {}):
            usage = payload['metadata']['usage']
            payload['estimated_cost'] = estimate_cost({
                'input_tokens': usage['prompt_tokens'],
                'output_tokens': usage['completion_tokens'],
                'cached_input_tokens': (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0),
                'embedding_input_tokens': 0,
            }, config['pricing'])
        if payload["type"] in {"completed", "error"}:
            payload["type"] = "generation_" + payload["type"]
        trace.append({
            "elapsed_ms": (clock.time() - started) * 1000,
            "event": redact(payload, secrets),
        })

    record({
        "type": "request_context", "principal": context.principal.model_dump(),
        "question": body.question,
    })

    async def persist(state, error_code=None, terminal=None):
        nonlocal finalized, persist_attempted, stored
        if finalized:
            return stored
        if persist_attempted:
            raise RuntimeError("Finalization already attempted")
        persist_attempted = True
        stats = terminal.get("stats") if terminal is not None else None
        if stats is None:
            stats = {} if agent_started else zero_stats()
        llm_usage_complete = (
            "llm_calls" in stats
            and stats["llm_calls"] == stats.get("model_calls_with_usage")
        )
        searches = set()
        search_done = set()
        embedding_usage_complete = True
        for item in trace:
            event = item["event"]
            if event.get("name") != "search_knowledge":
                continue
            key = event.get("call_id")
            if event["type"] == "tool_started":
                searches.add(key)
            elif event["type"] == "tool_completed":
                search_done.add(key)
                result = event["result"]
                if not result.get("ok") and result.get("error", {}).get("code") not in {
                    "invalid_arguments", "unknown_tool", "tool_access_denied",
                }:
                    embedding_usage_complete = False
        memory_started = any(item['event']['type'] == 'memory_search_started' for item in trace)
        memory_done = any(item['event']['type'] == 'memory_search_completed' for item in trace)
        embedding_usage_complete = embedding_usage_complete and searches <= search_done
        embedding_usage_complete = embedding_usage_complete and (not memory_started or memory_done)
        usage_complete = llm_usage_complete and embedding_usage_complete
        metrics = {
            "stats": stats, "usage_complete": usage_complete,
            "llm_usage_complete": llm_usage_complete,
            "embedding_usage_complete": embedding_usage_complete,
            "first_text_ms": first_text_ms,
            "duration_ms": (clock.time() - started) * 1000,
        }
        metrics['estimated_cost'] = estimate_cost(stats, config['pricing'], complete=usage_complete)
        if terminal is not None:
            metrics["generation_finished_ms"] = terminal.get("duration_ms")
        if not usage_complete:
            metrics["usage_unavailable_reason"] = "request_interrupted_or_usage_missing"
        with anyio.fail_after(cleanup_timeout, shield=True):
            stored = await store.finish_request(
                context.principal, row["request_id"], state=state,
                answer="".join(answer), error_code=error_code,
                metrics=metrics, events=trace,
                response={"proposals": proposals},
            )
        finalized = stored["state"] != "running"
        return stored

    def error_event(code, message, replayed=False):
        return {
            "type": "error", "request_id": request_id,
            "code": code, "message": message, "replayed": replayed,
        }

    async def abandon():
        if not finalized and not persist_attempted:
            record({"type": "client_disconnected"})
            try:
                await persist("cancelled", "client_disconnected")
            except Exception as error:
                logger.error("Cancellation persistence failed: request_id=%s exception_type=%s", request_id, type(error).__name__)

    async def events():
        nonlocal first_text_ms, agent_started
        acquired = False
        try:
            yield encode_event(opening(False))
            async with asyncio.timeout_at(started + config["request_timeout_seconds"]):
                await slots.acquire()
            acquired = True
            async with asyncio.timeout_at(started + config["request_timeout_seconds"]):
                history = await get_history(
                    context.principal, body.dialogue_id,
                    max_turns=config.get("max_history_turns", 10),
                )
            record({"type": "history_loaded", "messages": history})
            async with (
                httpx.AsyncClient(base_url=os.environ.get("DOMAIN_API_URL", "http://domain:8000"), timeout=5.0) as domain,
                httpx.AsyncClient() as model,
            ):
                agent_started = True
                stream = run_agent(
                    body.question, context=context, domain_client=domain,
                    model_client=model, config=config, started_at=started,
                    prior_messages=history,
                )
                async with aclosing(stream):
                    async for event in stream:
                        record(event)
                        kind = event["type"]
                        if kind == "text_delta":
                            answer.append(event["text"])
                            if event["text"].strip() and first_text_ms is None:
                                first_text_ms = (clock.time() - started) * 1000
                        elif kind == "proposal":
                            proposals.append({key: value for key, value in event.items() if key != "type"})
                        elif kind in {"completed", "error"}:
                            result = await persist(
                                "completed" if kind == "completed" else "failed",
                                None if kind == "completed" else event["code"],
                                event,
                            )
                            if result["state"] != "completed":
                                yield encode_event(error_event(result["error_code"], "Не удалось завершить запрос."))
                            else:
                                yield encode_event({
                                    **event, "request_id": request_id,
                                    "dialogue_id": dialogue_id, "replayed": False,
                                    "first_text_ms": first_text_ms,
                                    "duration_ms": (clock.time() - started) * 1000,
                                })
                            return
                        visible = public_event(event, request_id)
                        if visible is not None:
                            yield encode_event(visible)
            result = await persist("failed", "stream_incomplete")
            yield encode_event(error_event(result["error_code"], "Поток завершился без полного ответа."))
        except TimeoutError:
            code = "storage_unavailable"
            if not persist_attempted:
                try:
                    result = await persist("failed", "request_timeout" if acquired else "queue_timeout")
                    code = result["error_code"]
                except Exception as storage_error:
                    logger.error("Timeout persistence failed: request_id=%s exception_type=%s", request_id, type(storage_error).__name__)
            yield encode_event(error_event(code, "Истёк срок ожидания или не удалось зафиксировать результат. Проверьте состояние запроса."))
        except Exception as error:
            record({"type": "api_exception", "exception_type": type(error).__name__})
            logger.error("Chat failed: request_id=%s exception_type=%s", request_id, type(error).__name__)
            if not persist_attempted:
                try:
                    await persist("failed", "internal_error")
                except Exception as storage_error:
                    logger.error("Result persistence failed: request_id=%s exception_type=%s", request_id, type(storage_error).__name__)
            code = (stored["error_code"] or "internal_error") if finalized else "storage_unavailable"
            yield encode_event(error_event(code, "Не удалось завершить обработку запроса."))
        finally:
            if acquired:
                slots.release()

    return ClosingStreamingResponse(
        events(), media_type="text/event-stream", headers=headers,
        on_close=abandon, cleanup_timeout=cleanup_timeout + 1,
    )


@router.get("/requests/{request_id}")
async def request_state(request_id: UUID, context: AuthContext = Depends(authenticate)):
    row = await storage_call(store.get_request(context.principal, request_id))
    return {key: row[key] for key in (
        "request_id", "dialogue_id", "state", "answer", "response", "error_code",
        "config_version", "config_hash", "configuration", "metrics", "created_at", "deadline_at", "finished_at",
    )}


@router.get("/requests/{request_id}/events")
async def request_events(request_id: UUID, context: AuthContext = Depends(authenticate)):
    rows = await storage_call(store.get_events(context.principal, request_id))
    return {"request_id": request_id, "events": rows}
