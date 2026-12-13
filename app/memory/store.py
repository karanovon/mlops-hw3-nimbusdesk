# Owner-scoped source of truth and version-checked pgvector retrieval.
import asyncio
import hashlib
import json
import math
import re
from dataclasses import asdict
from uuid import uuid4

import psycopg

from app.knowledge.embeddings import embed_texts, load_settings
from app.storage.dialogues import connect
from app.storage.errors import StorageError


def profile_id():
    settings = load_settings()
    value = json.dumps({
        'model': settings.model, 'dimensions': settings.dimensions,
        'input_version': 'memory-key-value-v1',
    }, sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def embedding_text(key, value):
    return f'{key}\n\n{value}'


def validate_value(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 1000:
        raise StorageError(422, 'invalid_memory_value')
    return value.strip()


def validate_version(version):
    if type(version) is not int or version < 1:
        raise StorageError(422, 'invalid_memory_version')


async def compute(text):
    # Only the bounded provider call runs in a thread, never a DB mutation.
    # Cancelling the coroutine cannot cause a late memory write.
    batch = await asyncio.to_thread(embed_texts, [text])
    settings = load_settings()
    if batch.model != settings.model or len(batch.vectors) != 1:
        raise ValueError('Invalid memory embedding response')
    vector = batch.vectors[0]
    if (
        len(vector) != settings.dimensions
        or any(type(v) not in (int, float) for v in vector)
        or not all(math.isfinite(v) for v in vector) or not any(vector)
    ):
        raise ValueError('Invalid memory vector')
    usage = asdict(batch)
    del usage['vectors']
    return json.dumps(vector, allow_nan=False), usage


def view(row):
    return {
        'memory_id': str(row['memory_id']), 'key': row['memory_key'],
        'value': row['content'], 'version': row['version'],
        'deleted': row['deleted'],
        'created_at': row['created_at'], 'updated_at': row['updated_at'],
    }


async def owned(connection, principal, memory_id):
    cursor = await connection.execute('''
        SELECT * FROM memory.facts
        WHERE memory_id = %s AND user_id = %s AND tenant_id = %s
    ''', (memory_id, principal.user_id, principal.tenant_id))
    row = await cursor.fetchone()
    if row is None:
        raise StorageError(404, 'memory_not_found')
    return row


async def get_memory(principal, memory_id):
    async with await connect() as connection:
        return view(await owned(connection, principal, memory_id))


async def list_memories(principal, *, limit=100, offset=0):
    if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or offset < 0:
        raise StorageError(422, 'invalid_pagination')
    async with await connect() as connection:
        cursor = await connection.execute('''
            SELECT * FROM memory.facts
            WHERE user_id = %s AND tenant_id = %s AND NOT deleted
            ORDER BY updated_at DESC, memory_id LIMIT %s OFFSET %s
        ''', (principal.user_id, principal.tenant_id, limit, offset))
        return [view(row) for row in await cursor.fetchall()]


async def write_vector(connection, row, vector):
    # Re-check the canonical row, including when rebuilding concurrently
    # with an update/deletion. A stale vector can never revive a fact.
    await connection.execute('''
        INSERT INTO memory.embeddings (memory_id, version, profile_id, embedding)
        SELECT memory_id, version, %s, %s::vector
        FROM memory.facts
        WHERE memory_id = %s AND version = %s AND NOT deleted
        ON CONFLICT (memory_id, version, profile_id) DO NOTHING
    ''', (profile_id(), vector, row['memory_id'], row['version']))


async def create_memory(principal, key, value):
    if not isinstance(key, str) or re.fullmatch(r'[A-Za-z0-9._:-]{1,80}', key) is None:
        raise StorageError(422, 'invalid_memory_key')
    value = validate_value(value)
    # Reject retries/duplicate keys before any paid call.
    async with await connect() as connection:
        cursor = await connection.execute('''
            SELECT 1 FROM memory.facts
            WHERE user_id = %s AND tenant_id = %s AND memory_key = %s
        ''', (principal.user_id, principal.tenant_id, key))
        if await cursor.fetchone():
            raise StorageError(409, 'memory_key_exists')
    vector, usage = await compute(embedding_text(key, value))
    try:
        async with await connect() as connection:
            cursor = await connection.execute('''
                INSERT INTO memory.facts (memory_id, user_id, tenant_id, memory_key, content)
                VALUES (%s, %s, %s, %s, %s) RETURNING *
            ''', (uuid4(), principal.user_id, principal.tenant_id, key, value))
            row = await cursor.fetchone()
            await write_vector(connection, row, vector)
    except psycopg.errors.UniqueViolation:
        raise StorageError(409, 'memory_key_exists') from None
    return {'memory': view(row), 'embedding_usage': usage}


async def update_memory(principal, memory_id, value, version):
    value = validate_value(value)
    validate_version(version)
    async with await connect() as connection:
        original = await owned(connection, principal, memory_id)
        if original['deleted']:
            raise StorageError(410, 'memory_deleted')
        if original['version'] != version:
            raise StorageError(409, 'memory_version_conflict')
    vector, usage = await compute(embedding_text(original['memory_key'], value))
    async with await connect() as connection:
        cursor = await connection.execute('''
            UPDATE memory.facts
            SET content = %s, version = version + 1, updated_at = clock_timestamp()
            WHERE memory_id = %s AND user_id = %s AND tenant_id = %s
              AND version = %s AND NOT deleted RETURNING *
        ''', (value, memory_id, principal.user_id, principal.tenant_id, version))
        row = await cursor.fetchone()
        if row is None:
            raise StorageError(409, 'memory_version_conflict')
        await write_vector(connection, row, vector)
    return {'memory': view(row), 'embedding_usage': usage}


async def delete_memory(principal, memory_id, version):
    validate_version(version)
    async with await connect() as connection:
        await owned(connection, principal, memory_id)
        cursor = await connection.execute('''
            UPDATE memory.facts
            SET content = '', deleted = true, version = version + 1,
                updated_at = clock_timestamp()
            WHERE memory_id = %s AND user_id = %s AND tenant_id = %s
              AND version = %s AND NOT deleted RETURNING *
        ''', (memory_id, principal.user_id, principal.tenant_id, version))
        row = await cursor.fetchone()
        if row is None:
            raise StorageError(409, 'memory_version_conflict')
        # Keep old vectors deliberately: version/tombstone validation,
        # rather than best-effort deletion from an index, enforces erasure.
        return view(row)


async def search_memories(principal, query, *, top_k=3):
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 2000:
        raise StorageError(422, 'invalid_memory_query')
    if type(top_k) is not int or not 1 <= top_k <= 5:
        raise StorageError(422, 'invalid_memory_top_k')
    report = {
        'query': query, 'profile_id': profile_id(),
        'filters': {'user_id': principal.user_id, 'tenant_id': principal.tenant_id,
                    'deleted': False, 'version': 'current'},
        'results': [], 'embedding_usage': None,
    }
    async with await connect() as connection:
        cursor = await connection.execute('''
            SELECT count(*) AS active,
                   count(*) FILTER (WHERE e.memory_id IS NULL) AS missing
            FROM memory.facts f LEFT JOIN memory.embeddings e
              ON e.memory_id = f.memory_id AND e.version = f.version AND e.profile_id = %s
            WHERE f.user_id = %s AND f.tenant_id = %s AND NOT f.deleted
        ''', (profile_id(), principal.user_id, principal.tenant_id))
        state = await cursor.fetchone()
        if state['missing']:
            raise StorageError(503, 'memory_index_not_ready')
        if not state['active']:
            return report
    vector, usage = await compute(query.strip())
    async with await connect() as connection:
        # Owner and validity predicates apply to the candidate set before
        # ranking. Never trust content cached in an index hit.
        cursor = await connection.execute('''
            WITH eligible AS MATERIALIZED (
                SELECT f.memory_id, f.memory_key, f.content, f.version, e.embedding
                FROM memory.facts f JOIN memory.embeddings e
                  ON e.memory_id = f.memory_id AND e.version = f.version AND e.profile_id = %s
                WHERE f.user_id = %s AND f.tenant_id = %s AND NOT f.deleted
            )
            SELECT memory_id, memory_key AS key, content AS value, version,
                   1 - (embedding <=> %s::vector) AS score
            FROM eligible ORDER BY score DESC, memory_id LIMIT %s
        ''', (profile_id(), principal.user_id, principal.tenant_id, vector, top_k))
        rows = await cursor.fetchall()
    report['results'] = [{**row, 'memory_id': str(row['memory_id'])} for row in rows]
    report['embedding_usage'] = usage
    return report


async def reindex_memories():
    async with await connect() as connection:
        cursor = await connection.execute('''
            SELECT f.* FROM memory.facts f
            LEFT JOIN memory.embeddings e
              ON e.memory_id = f.memory_id AND e.version = f.version AND e.profile_id = %s
            WHERE NOT f.deleted AND e.memory_id IS NULL
            ORDER BY f.memory_id
        ''', (profile_id(),))
        rows = await cursor.fetchall()
    tokens = 0
    for row in rows:
        vector, usage = await compute(embedding_text(row['memory_key'], row['content']))
        tokens += usage['input_tokens']
        async with await connect() as connection:
            await write_vector(connection, row, vector)
    return {'attempted': len(rows), 'input_tokens': tokens, 'profile_id': profile_id()}
