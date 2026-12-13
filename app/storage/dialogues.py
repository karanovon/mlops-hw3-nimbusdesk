from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from app.storage.errors import StorageError
from domain.db import connection_kwargs


async def connect():
    return await psycopg.AsyncConnection.connect(
        **connection_kwargs(), row_factory=dict_row,
    )


async def owned_dialogue(connection, principal, dialogue_id, *, lock=False):
    query = """
        SELECT * FROM agent.dialogues
        WHERE dialogue_id = %s AND user_id = %s AND tenant_id = %s
    """
    if lock:
        query += " FOR UPDATE"

    cursor = await connection.execute(
        query,
        (dialogue_id, principal.user_id, principal.tenant_id),
    )
    row = await cursor.fetchone()
    if row is None:
        raise StorageError(404, "dialogue_not_found")
    return row


async def create_dialogue(principal, title="Новый диалог"):
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 200:
        raise StorageError(422, "invalid_dialogue_title")

    async with await connect() as connection:
        cursor = await connection.execute(
            """
            INSERT INTO agent.dialogues
                (dialogue_id, user_id, tenant_id, title)
            VALUES (%s, %s, %s, %s)
            RETURNING *
            """,
            (uuid4(), principal.user_id, principal.tenant_id, title.strip()),
        )
        return await cursor.fetchone()


async def get_dialogue(principal, dialogue_id):
    async with await connect() as connection:
        return await owned_dialogue(connection, principal, dialogue_id)


async def list_dialogues(principal, *, limit=20, offset=0):
    if (
        type(limit) is not int or not 1 <= limit <= 100
        or type(offset) is not int or offset < 0
    ):
        raise StorageError(422, "invalid_pagination")

    async with await connect() as connection:
        cursor = await connection.execute(
            """
            SELECT * FROM agent.dialogues
            WHERE user_id = %s AND tenant_id = %s
            ORDER BY updated_at DESC, dialogue_id
            LIMIT %s OFFSET %s
            """,
            (principal.user_id, principal.tenant_id, limit, offset),
        )
        return await cursor.fetchall()


async def get_history(principal, dialogue_id, *, max_turns=10):
    if type(max_turns) is not int or not 1 <= max_turns <= 50:
        raise StorageError(422, "invalid_history_limit")

    async with await connect() as connection:
        await owned_dialogue(connection, principal, dialogue_id)
        cursor = await connection.execute(
            """
            WITH recent AS (
                SELECT request_id
                FROM agent.requests
                WHERE dialogue_id = %s AND user_id = %s AND tenant_id = %s
                  AND state = 'completed'
                  AND created_at >= COALESCE((
                      SELECT max(updated_at) FROM memory.facts
                      WHERE user_id = %s AND tenant_id = %s
                  ), '-infinity'::timestamptz)
                ORDER BY created_at DESC, request_id DESC
                LIMIT %s
            )
            SELECT m.role,
                CASE WHEN m.role = 'assistant' AND jsonb_array_length(coalesce(r.response->'proposals', '[]'::jsonb)) > 0
                    THEN m.content || E'\nМетаданные подготовленного предложения (оно не отправлено): '
                         || (r.response->'proposals')::text
                    ELSE m.content END AS content
            FROM agent.messages AS m
            JOIN recent USING (request_id)
            JOIN agent.requests r USING (request_id)
            ORDER BY m.message_id
            """,
            (
                dialogue_id, principal.user_id,
                principal.tenant_id, principal.user_id,
                principal.tenant_id, max_turns,
            ),
        )
        return await cursor.fetchall()
