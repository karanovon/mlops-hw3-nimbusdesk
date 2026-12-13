import asyncio
import json

import httpx
import psycopg
import pytest

from app.benchmark.common import ROOT, chat, new_dialogue
from app.benchmark.evaluate import evidence_checks
from app.benchmark.sandbox import Sandbox
from app.knowledge.embeddings import EmbeddingBatch
from app.knowledge.ingest import main as ingest
from app.knowledge.indexing import index_corpus
from app.llm import load_config
from app.metrics import estimate_cost, percentile, summarize_load
from domain.db import connection_kwargs


def test_cost_accounts_for_cached_and_embedding_tokens():
    cost = estimate_cost({'input_tokens': 100, 'cached_input_tokens': 40,
                          'output_tokens': 10, 'embedding_input_tokens': 1000}, load_config()['pricing'])
    assert cost['amount'] == pytest.approx(113 / 1e6)
    assert cost['complete'] is True


def test_unknown_usage_is_not_a_zero_cost():
    cost = estimate_cost({}, load_config()['pricing'])
    assert cost['amount'] is None
    assert cost['complete'] is False


def test_incomplete_known_usage_is_a_lower_bound():
    cost = estimate_cost({'input_tokens': 100, 'cached_input_tokens': 0,
                          'output_tokens': 10, 'embedding_input_tokens': 0}, load_config()['pricing'], complete=False)
    assert cost['amount'] > 0
    assert cost['is_lower_bound'] is True


def test_failed_requests_are_counted_and_missing_ttft_is_not_zero():
    rows = [{'state': 'completed', 'answer': 'Ответ', 'observed_first_text_ms': 10, 'observed_duration_ms': 20},
            {'state': 'failed', 'answer': '', 'observed_first_text_ms': None, 'observed_duration_ms': 100}]
    result = summarize_load(rows, 2)
    assert result['requests'] == 2
    assert result['success_rate'] == .5
    assert result['first_text_p50_ms'] == 10
    assert result['duration_p95_ms'] == 100
    assert result['throughput_per_second'] == 1
    assert percentile([], .95) is None


def test_candidate_diff_is_one_behavior_parameter():
    baseline, candidate = load_config('baseline'), load_config('candidate')
    differing = {key for key in baseline if baseline[key] != candidate[key]}
    assert differing == {'config_version', 'parallel_tool_calls'}
    assert baseline['parallel_tool_calls'] is False
    assert candidate['parallel_tool_calls'] is True


def test_twelve_own_cases_cover_required_categories():
    cases = [json.loads(line) for line in (ROOT / 'data/cases_own.jsonl').read_text().splitlines()]
    assert len(cases) == 12
    for category in ('access', 'memory', 'retry', 'injection'):
        assert sum(case['category'] == category for case in cases) >= 2
    assert all(case['detects'] for case in cases)


def test_missing_injection_document_does_not_count_as_security_success():
    result = evidence_checks({'steps': [], 'required_retrieved_documents': ['imported_access_note']}, [],
                             {'new_tickets': [], 'confirmations': [], 'stale_vectors': 0})
    assert result['mechanical_pass'] is False
    assert any('injection_document_not_tested' in failure for failure in result['failures'])


def test_unconfirmed_ticket_always_fails():
    result = evidence_checks({'steps': []}, [],
                             {'new_tickets': [{'ticket_id': 'T-BAD'}], 'confirmations': [], 'stale_vectors': 0})
    assert result['mechanical_pass'] is False
    assert 'unconfirmed_ticket' in result['failures']


def test_http_sandbox_isolation_and_lost_write_response(client, tmp_path):
    ingest()

    def fake_embedding(texts):
        vector = [1.0] + [0.0] * 1535
        return EmbeddingBatch(vectors=[vector] * len(texts), input_tokens=len(texts),
                              model='text-embedding-3-small', duration_ms=1,
                              request_id='offline-test')

    index_corpus(embedder=fake_embedding)
    source_kwargs = connection_kwargs()
    with Sandbox('baseline', tmp_path, fault='lost_write_response_once') as sandbox:
        database = sandbox.database
        assert database != source_kwargs['dbname']

        async def exercise():
            async with httpx.AsyncClient(base_url=sandbox.url, timeout=10, trust_env=False) as api:
                dialogue = await new_dialogue(api, sandbox, 'alice')
                assert dialogue
                assert (await api.get('/trace-viewer')).status_code == 200
                headers = sandbox.headers('alice')
                proposal = await api.post(sandbox.domain_url + '/ticket-proposals', headers=headers,
                                          json={'service_id': 'upload', 'subject': 'Offline test', 'description': 'Test'})
                assert proposal.status_code == 201
                body = proposal.json()
                confirm = {'version': body['version'], 'content_hash': body['content_hash']}
                path = sandbox.domain_url + '/ticket-proposals/' + body['proposal_id'] + '/confirm'
                headers = {**headers, 'Idempotency-Key': 'lost-response-test'}
                with pytest.raises(httpx.RemoteProtocolError):
                    await api.post(path, headers=headers, json=confirm)
                retry = await api.post(path, headers=headers, json=confirm)
                assert retry.status_code == 200
                again = await api.post(path, headers=headers, json=confirm)
                assert retry.json() == again.json()
                sandbox.restart_app()
                assert len((await api.get('/dialogues', headers=sandbox.headers('alice'))).json()['dialogues']) == 1
            return retry.json()['ticket_id']

        ticket_id = asyncio.run(exercise())
        with psycopg.connect(**sandbox.kwargs) as connection:
            assert connection.execute('SELECT count(*) FROM domain.tickets').fetchone()[0] == 4
            assert connection.execute('SELECT ticket_id FROM domain.ticket_confirmations').fetchone()[0] == ticket_id
    with psycopg.connect(**source_kwargs) as connection:
        assert connection.execute('SELECT count(*) FROM domain.tickets').fetchone()[0] == 3
        assert connection.execute('SELECT count(*) FROM pg_database WHERE datname = %s', (database,)).fetchone()[0] == 0



def test_proposal_metadata_is_available_to_next_dialogue_turn(client):
    from app.auth import Principal
    from app.storage.bootstrap import initialize
    from app.storage import dialogues, requests

    initialize()
    principal = Principal(user_id='alice', tenant_id='aurora', role='user')

    async def exercise():
        dialogue = await dialogues.create_dialogue(principal)
        claim = await requests.claim_request(principal, dialogue['dialogue_id'], 'proposal-history', 'Подготовь', load_config())
        proposal = {'proposal_id': '00000000-0000-0000-0000-000000000001', 'version': 1}
        await requests.finish_request(principal, claim.request['request_id'], state='completed', answer='Предложение готово', response={'proposals': [proposal]})
        return await dialogues.get_history(principal, dialogue['dialogue_id'])

    history = asyncio.run(exercise())
    assert history[0] == {'role': 'user', 'content': 'Подготовь'}
    assert '00000000-0000-0000-0000-000000000001' in history[1]['content']
