import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from app.storage.dialogues import connect, owned_dialogue
from app.storage.errors import StorageError


@dataclass(frozen=True)
class RequestClaim:
    created: bool
    request: dict


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


async def owned_request(connection, principal, request_id):
    cursor = await connection.execute(
        """
        SELECT * FROM agent.requests
        WHERE request_id = %s AND user_id = %s AND tenant_id = %s
        """,
        (request_id, principal.user_id, principal.tenant_id),
    )
    row = await cursor.fetchone()
    if row is None:
        raise StorageError(404, "request_not_found")
    return row


async def expire_dialogue_requests(connection, principal, dialogue_id):
    await connection.execute(
        """
        UPDATE agent.requests
        SET state = 'failed',
            error_code = 'request_timeout',
            finished_at = clock_timestamp()
        WHERE dialogue_id = %s AND user_id = %s AND tenant_id = %s
          AND state = 'running' AND deadline_at <= clock_timestamp()
        """,
        (dialogue_id, principal.user_id, principal.tenant_id),
    )


async def claim_request(
    principal,
    dialogue_id,
    idempotency_key,
    question,
    configuration,
    *,
    remaining_seconds=None,
):
    dialogue_id = UUID(str(dialogue_id))
    if (
        not isinstance(idempotency_key, str)
        or re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", idempotency_key) is None
    ):
        raise StorageError(422, "invalid_idempotency_key")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 3000:
        raise StorageError(422, "invalid_question")
    question = question.strip()

    timeout = float(configuration["request_timeout_seconds"])
    if remaining_seconds is not None:
        timeout = min(timeout, float(remaining_seconds))
    if not math.isfinite(timeout) or timeout <= 0:
        raise StorageError(408, "request_timeout")
    deadline = datetime.now(timezone.utc) + timedelta(seconds=timeout)

    snapshot = json.loads(canonical(configuration))
    payload_hash = fingerprint({
        "dialogue_id": str(dialogue_id),
        "question": question,
    })
    lock_key = fingerprint({
        "tenant_id": principal.tenant_id,
        "user_id": principal.user_id,
        "idempotency_key": idempotency_key,
    })

    async with await connect() as connection:
        await connection.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (lock_key,),
        )
        cursor = await connection.execute(
            """
            SELECT * FROM agent.requests
            WHERE tenant_id = %s AND user_id = %s AND idempotency_key = %s
            """,
            (principal.tenant_id, principal.user_id, idempotency_key),
        )
        existing = await cursor.fetchone()

        if existing is not None:
            if existing["payload_hash"] != payload_hash:
                raise StorageError(409, "idempotency_conflict")
            await owned_dialogue(
                connection, principal, existing["dialogue_id"], lock=True,
            )
            await expire_dialogue_requests(
                connection, principal, existing["dialogue_id"],
            )
            row = await owned_request(
                connection, principal, existing["request_id"],
            )
            return RequestClaim(False, row)

        await owned_dialogue(connection, principal, dialogue_id, lock=True)
        await expire_dialogue_requests(connection, principal, dialogue_id)

        cursor = await connection.execute(
            """
            SELECT request_id FROM agent.requests
            WHERE dialogue_id = %s AND state = 'running'
            """,
            (dialogue_id,),
        )
        if await cursor.fetchone() is not None:
            raise StorageError(409, "dialogue_busy")

        if deadline <= datetime.now(timezone.utc):
            raise StorageError(408, "request_timeout")

        request_id = uuid4()
        cursor = await connection.execute(
            """
            INSERT INTO agent.requests
                (request_id, dialogue_id, user_id, tenant_id,
                 idempotency_key, payload_hash, question, state,
                 configuration, config_version, config_hash, deadline_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'running',
                    %s, %s, %s, %s)
            RETURNING *
            """,
            (
                request_id, dialogue_id, principal.user_id, principal.tenant_id,
                idempotency_key, payload_hash, question,
                Jsonb(snapshot), snapshot["config_version"],
                fingerprint(snapshot), deadline,
            ),
        )
        row = await cursor.fetchone()
        await connection.execute(
            """
            INSERT INTO agent.messages (dialogue_id, request_id, role, content)
            VALUES (%s, %s, 'user', %s)
            """,
            (dialogue_id, request_id, question),
        )
        return RequestClaim(True, row)


async def get_request(principal, request_id):
    request_id = UUID(str(request_id))
    async with await connect() as connection:
        initial = await owned_request(connection, principal, request_id)
        await owned_dialogue(
            connection, principal, initial["dialogue_id"], lock=True,
        )
        await expire_dialogue_requests(
            connection, principal, initial["dialogue_id"],
        )
        return await owned_request(connection, principal, request_id)


async def save_events(connection, request_id, events):
    rows = []
    for item in events:
        event = item["event"]
        elapsed = float(item["elapsed_ms"])
        if (
            not isinstance(event, dict)
            or not isinstance(event.get("type"), str)
            or not event["type"]
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("Invalid trace event")
        rows.append((request_id, event["type"], elapsed, Jsonb(event)))

    if rows:
        async with connection.cursor() as cursor:
            await cursor.executemany(
                """
                INSERT INTO agent.events
                    (request_id, event_type, elapsed_ms, payload)
                VALUES (%s, %s, %s, %s)
                """,
                rows,
            )


async def finish_request(
    principal,
    request_id,
    *,
    state,
    answer="",
    metrics=None,
    error_code=None,
    events=(),
    response=None,
):
    request_id = UUID(str(request_id))
    if state not in {"completed", "cancelled", "failed"}:
        raise ValueError("Invalid terminal state")
    if state == "completed":
        if not answer.strip() or error_code is not None:
            raise ValueError("Completed response requires text and no error")
    elif not error_code:
        raise ValueError("Failure or cancellation requires an error code")
    if metrics is not None and not isinstance(metrics, dict):
        raise ValueError("Metrics must be an object")
    metrics = metrics or {"usage_unavailable_reason": "not_recorded"}
    if response is not None and not isinstance(response, dict):
        raise ValueError("Response must be an object")
    response = response or {}

    async with await connect() as connection:
        initial = await owned_request(connection, principal, request_id)
        await owned_dialogue(
            connection, principal, initial["dialogue_id"], lock=True,
        )
        current = await owned_request(connection, principal, request_id)
        was_terminal = current["state"] != "running"

        if was_terminal:
            # Completed results are immutable. An expired request may receive
            # its worker's late diagnostic data, without becoming completed.
            if current["state"] == "completed" or current["metrics"]:
                return current
            state = current["state"]
            error_code = current["error_code"]
        elif state == "completed":
            cursor = await connection.execute(
                "SELECT clock_timestamp() >= %s AS expired",
                (current["deadline_at"],),
            )
            if (await cursor.fetchone())["expired"]:
                state = "failed"
                error_code = "request_timeout"

        if state == "completed" and not was_terminal:
            await connection.execute(
                """
                INSERT INTO agent.messages
                    (dialogue_id, request_id, role, content)
                VALUES (%s, %s, 'assistant', %s)
                """,
                (current["dialogue_id"], request_id, answer),
            )

        await save_events(connection, request_id, events)
        cursor = await connection.execute(
            """
            UPDATE agent.requests
            SET state = %s, answer = %s, response = %s, metrics = %s, error_code = %s,
                finished_at = coalesce(finished_at, clock_timestamp())
            WHERE request_id = %s
            RETURNING *
            """,
            (state, answer, Jsonb(response), Jsonb(metrics), error_code, request_id),
        )
        result = await cursor.fetchone()
        await connection.execute(
            """
            UPDATE agent.dialogues SET updated_at = clock_timestamp()
            WHERE dialogue_id = %s
            """,
            (current["dialogue_id"],),
        )
        return result


async def get_events(principal, request_id):
    request_id = UUID(str(request_id))
    async with await connect() as connection:
        await owned_request(connection, principal, request_id)
        cursor = await connection.execute(
            """
            SELECT event_id, event_type, elapsed_ms, payload
            FROM agent.events
            WHERE request_id = %s
            ORDER BY event_id
            """,
            (request_id,),
        )
        return await cursor.fetchall()
