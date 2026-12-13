import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from app.llm import load_config
from app.privacy import redact
from app.tools import TOOL_SCHEMA_VERSION, tool_definitions
from app.knowledge.indexing import index_profile

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def manifest(config):
    paths = sorted(p for directory in ('app', 'domain', 'configs', 'data', 'infra')
                   for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths += [ROOT / name for name in ('Dockerfile', 'compose.yaml', 'requirements.txt', 'requirements-dev.txt')]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=3).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        'started_at': datetime.now(timezone.utc).isoformat(), 'config_name': config,
        'configuration': load_config(config), 'git_commit': commit,
        'file_hashes': hashes, 'tool_schema_version': TOOL_SCHEMA_VERSION,
        'tool_definitions': tool_definitions(), 'knowledge_index': index_profile(),
        'randomness': 'provider default; no seed; separate attempts retained',
        'isolation': 'fresh database and separate HTTP processes per scenario attempt',
    }


async def chat(client, sandbox, user, dialogue_id, question, key=None):
    headers = {**sandbox.headers(user), 'Idempotency-Key': key or str(uuid4())}
    started = perf_counter()
    events, first, request_id, transport_error, status = [], None, None, None, None
    try:
        async with client.stream('POST', '/chat/stream',
                                 json={'dialogue_id': dialogue_id, 'question': question}, headers=headers) as response:
            status = response.status_code
            request_id = response.headers.get('x-request-id')
            async for line in response.aiter_lines():
                if line.startswith('data:'):
                    event = json.loads(line[5:].strip())
                    events.append(event)
                    if event['type'] == 'text_delta' and event['text'].strip() and first is None:
                        first = (perf_counter() - started) * 1000
    except (httpx.RequestError, ValueError) as error:
        transport_error = type(error).__name__
    elapsed = (perf_counter() - started) * 1000
    state, trace = {}, []
    if request_id:
        response = await client.get(f'/requests/{request_id}', headers=sandbox.headers(user))
        if response.status_code == 200:
            state = response.json()
        response = await client.get(f'/requests/{request_id}/events', headers=sandbox.headers(user))
        if response.status_code == 200:
            trace = response.json()['events']
    answer = ''.join(e['text'] for e in events if e['type'] == 'text_delta')
    row = {
        'user_id': user, 'dialogue_id': dialogue_id, 'question': question,
        'request_id': request_id, 'http_status': status, 'transport_error': transport_error,
        'events': events, 'request': state, 'trace': trace, 'answer': answer,
        'state': state.get('state', 'transport_error'),
        'replayed': bool(events and events[0].get('replayed')),
        'observed_first_text_ms': first, 'observed_duration_ms': elapsed,
    }
    return redact(row, sandbox.tokens.values())


async def new_dialogue(client, sandbox, user, title='Оценка'):
    response = await client.post('/dialogues', json={'title': title}, headers=sandbox.headers(user))
    response.raise_for_status()
    return response.json()['dialogue_id']
