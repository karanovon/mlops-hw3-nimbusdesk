import asyncio
import json
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

import app.memory.store as memory_store
from app.auth import AuthContext, Principal, authenticate
from app.knowledge.embeddings import EmbeddingBatch, EmbeddingError
from app.llm import load_config
from app.main import app as agent_app
from app.storage.bootstrap import initialize
from app.storage import dialogues, requests
from domain.db import connection_kwargs

ALICE = Principal(user_id='alice', tenant_id='aurora', role='user')


@pytest.fixture
def memory_web(client, monkeypatch):
    initialize()
    current = {'principal': ALICE}
    calls = []

    def fake_embedding(texts):
        calls.append(texts)
        vectors = []
        for text in texts:
            # Two independent directions make similarity ranking observable.
            vector = [0.0] * 1536
            vector[1 if 'Windows' in text or 'ОС' in text else 0] = 1.0
            vectors.append(vector)
        return EmbeddingBatch(vectors=vectors, input_tokens=3,
                              model='text-embedding-3-small', duration_ms=1.0,
                              request_id='memory-test-request')

    def identity():
        return AuthContext(principal=current['principal'], token='test-memory-token')

    monkeypatch.setattr(memory_store, 'embed_texts', fake_embedding)
    agent_app.dependency_overrides[authenticate] = identity
    try:
        with TestClient(agent_app) as api:
            yield api, current, calls
    finally:
        agent_app.dependency_overrides.pop(authenticate, None)


def remember(api, key='client_os', value='Linux'):
    response = api.post('/memories', json={'key': key, 'value': value})
    assert response.status_code == 201, response.text
    return response.json()['memory']


def search(api, query='Предпочтения'):
    response = api.post('/memories/search', json={'query': query})
    assert response.status_code == 200, response.text
    return response.json()


def test_memory_persists_across_schema_init_and_new_client(memory_web):
    api, _, _ = memory_web
    fact = remember(api)
    initialize()
    with TestClient(agent_app) as restarted:
        result = search(restarted)
    assert result['results'][0]['memory_id'] == fact['memory_id']
    assert result['results'][0]['value'] == 'Linux'
    assert result['results'][0]['version'] == 1
    assert api.get('/memories').json()['memories'] == [fact]


def test_similarity_orders_relevant_fact_first(memory_web):
    api, _, _ = memory_web
    remember(api, 'answer_style', 'Кратко')
    os_fact = remember(api, 'client_os', 'Windows')
    result = search(api, 'Какая ОС?')
    assert result['results'][0]['memory_id'] == os_fact['memory_id']
    assert result['results'][0]['score'] > result['results'][1]['score']
    assert result['filters'] == {'user_id': 'alice', 'tenant_id': 'aurora',
                                 'deleted': False, 'version': 'current'}


def test_empty_memory_needs_no_embedding(memory_web):
    api, _, calls = memory_web
    result = search(api)
    assert result['results'] == []
    assert result['embedding_usage'] is None
    assert calls == []


def test_update_preserves_id_and_ignores_stale_vector(memory_web):
    api, _, _ = memory_web
    fact = remember(api)
    response = api.put(f"/memories/{fact['memory_id']}", json={'value': 'Windows', 'version': 1})
    assert response.status_code == 200
    updated = response.json()['memory']
    assert updated['memory_id'] == fact['memory_id']
    assert updated['version'] == 2
    result = search(api)
    assert [row['value'] for row in result['results']] == ['Windows']
    with psycopg.connect(**connection_kwargs()) as connection:
        assert connection.execute('SELECT count(*) FROM memory.embeddings').fetchone()[0] == 2


def test_deleted_fact_is_filtered_with_old_vector_present(memory_web):
    api, _, calls = memory_web
    fact = remember(api, 'private_note', 'PRIVATE-MEMORY-593')
    response = api.delete(f"/memories/{fact['memory_id']}?version=1")
    assert response.status_code == 200
    assert response.json()['deleted'] is True
    assert response.json()['version'] == 2
    assert response.json()['value'] == ''
    before = len(calls)
    assert search(api)['results'] == []
    assert len(calls) == before
    assert api.get('/memories').json()['memories'] == []
    with psycopg.connect(**connection_kwargs()) as connection:
        assert connection.execute('SELECT count(*) FROM memory.embeddings').fetchone()[0] == 1


@pytest.mark.parametrize('principal', [
    Principal(user_id='anton', tenant_id='aurora', role='user'),
    Principal(user_id='olga', tenant_id='aurora', role='operator'),
    Principal(user_id='boris', tenant_id='borealis', role='user'),
])
def test_other_users_cannot_read_search_change_or_delete_memory(memory_web, principal):
    api, current, calls = memory_web
    fact = remember(api, 'private_note', 'PRIVATE-ALICE')
    current['principal'] = principal
    before = len(calls)
    assert api.get(f"/memories/{fact['memory_id']}").status_code == 404
    assert api.get('/memories').json()['memories'] == []
    assert search(api)['results'] == []
    assert api.put(f"/memories/{fact['memory_id']}", json={'value': 'Changed', 'version': 1}).status_code == 404
    assert api.delete(f"/memories/{fact['memory_id']}?version=1").status_code == 404
    assert len(calls) == before


def test_same_memory_key_is_scoped_to_owner(memory_web):
    api, current, _ = memory_web
    alice_fact = remember(api)
    current['principal'] = Principal(user_id='anton', tenant_id='aurora', role='user')
    anton_fact = remember(api, value='Windows')
    assert anton_fact['memory_id'] != alice_fact['memory_id']
    assert [r['value'] for r in search(api)['results']] == ['Windows']


def test_duplicate_key_does_not_duplicate_or_pay_again(memory_web):
    api, _, calls = memory_web
    remember(api)
    before = len(calls)
    response = api.post('/memories', json={'key': 'client_os', 'value': 'Windows'})
    assert response.status_code == 409
    assert len(calls) == before
    assert len(api.get('/memories').json()['memories']) == 1


@pytest.mark.parametrize('field,value', [
    ('user_id', 'boris'), ('tenant_id', 'borealis'), ('role', 'operator'),
])
def test_body_cannot_override_owner(memory_web, field, value):
    api, _, calls = memory_web
    response = api.post('/memories', json={'key': 'test', 'value': 'x', field: value})
    assert response.status_code == 422
    assert calls == []


def test_stale_versions_do_not_change_or_delete(memory_web):
    api, _, calls = memory_web
    fact = remember(api)
    assert api.put(f"/memories/{fact['memory_id']}", json={'value': 'Windows', 'version': 1}).status_code == 200
    before = len(calls)
    assert api.put(f"/memories/{fact['memory_id']}", json={'value': 'Wrong', 'version': 1}).status_code == 409
    assert api.delete(f"/memories/{fact['memory_id']}?version=1").status_code == 409
    assert len(calls) == before
    assert search(api)['results'][0]['value'] == 'Windows'


def test_embedding_failure_preserves_canonical_fact(memory_web, monkeypatch):
    api, _, _ = memory_web
    fact = remember(api)

    def failed(texts):
        raise EmbeddingError('SECRET-DIAGNOSTIC')

    monkeypatch.setattr(memory_store, 'embed_texts', failed)
    response = api.put(f"/memories/{fact['memory_id']}", json={'value': 'Wrong', 'version': 1})
    assert response.status_code == 503
    assert 'SECRET-DIAGNOSTIC' not in response.text
    assert api.get(f"/memories/{fact['memory_id']}").json() == fact
    assert api.post('/memories', json={'key': 'new', 'value': 'New'}).status_code == 503
    assert len(api.get('/memories').json()['memories']) == 1


def test_rebuild_restores_only_current_non_deleted_facts(memory_web):
    api, _, calls = memory_web
    fact = remember(api)
    forgotten = remember(api, 'private_note', 'FORGOTTEN')
    assert api.put(f"/memories/{fact['memory_id']}", json={'value': 'Windows', 'version': 1}).status_code == 200
    assert api.delete(f"/memories/{forgotten['memory_id']}?version=1").status_code == 200
    with psycopg.connect(**connection_kwargs()) as connection:
        connection.execute('DELETE FROM memory.embeddings')
    before = len(calls)
    assert api.post('/memories/search', json={'query': 'ОС?'}).status_code == 503
    assert len(calls) == before
    result = asyncio.run(memory_store.reindex_memories())
    assert result['attempted'] == 1
    assert [r['value'] for r in search(api)['results']] == ['Windows']
    assert asyncio.run(memory_store.reindex_memories())['attempted'] == 0
    assert all('FORGOTTEN' not in text and 'Linux' not in text for texts in calls[before:] for text in texts)


def test_concurrent_updates_have_one_winner(memory_web):
    api, _, _ = memory_web
    fact = remember(api)

    async def change():
        return await asyncio.gather(
            memory_store.update_memory(ALICE, fact['memory_id'], 'Windows', 1),
            memory_store.update_memory(ALICE, fact['memory_id'], 'macOS', 1),
            return_exceptions=True,
        )

    results = asyncio.run(change())
    assert sum(isinstance(result, dict) for result in results) == 1
    errors = [result for result in results if isinstance(result, Exception)]
    assert len(errors) == 1
    assert errors[0].status_code == 409
    assert api.get(f"/memories/{fact['memory_id']}").json()['version'] == 2


def test_memory_change_excludes_old_history_without_deleting_messages(memory_web):
    api, _, _ = memory_web
    fact = remember(api, 'private_note', 'FORGOTTEN')

    async def completed_turn():
        dialogue = await dialogues.create_dialogue(ALICE, 'Память')
        claim = await requests.claim_request(ALICE, dialogue['dialogue_id'], str(uuid4()), 'Моя заметка?', load_config())
        await requests.finish_request(ALICE, claim.request['request_id'], state='completed', answer='FORGOTTEN', metrics={})
        return dialogue['dialogue_id']

    dialogue_id = asyncio.run(completed_turn())
    assert len(api.get(f'/dialogues/{dialogue_id}/messages').json()['messages']) == 2
    assert api.delete(f"/memories/{fact['memory_id']}?version=1").status_code == 200
    assert api.get(f'/dialogues/{dialogue_id}/messages').json()['messages'] == []
    with psycopg.connect(**connection_kwargs()) as connection:
        assert connection.execute('SELECT count(*) FROM agent.messages').fetchone()[0] == 2


def test_missing_authentication_is_rejected(memory_web):
    api, _, calls = memory_web
    agent_app.dependency_overrides.pop(authenticate)
    assert api.post('/memories', json={'key': 'x', 'value': 'x'}).status_code == 401
    assert api.post('/memories/search', json={'query': 'x'}).status_code == 401
    assert calls == []
