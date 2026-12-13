import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import uuid4

from chat import BASE_URL, user_token

ROOT = Path(__file__).resolve().parents[1]


def api(path, token, body=None):
    request = Request(BASE_URL + path, data=None if body is None else json.dumps(body).encode(),
                      headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def switch(name):
    subprocess.run(['docker', 'compose', 'up', '-d', '--force-recreate', '--wait', 'app'],
                   env={**os.environ, 'AGENT_CONFIG': name}, cwd=ROOT, check=True)


def ask(token, dialogue):
    question = 'Для проверки версии ответь ровно одним словом: Готово'
    request = Request(BASE_URL + '/chat/stream',
                      data=json.dumps({'dialogue_id': dialogue, 'question': question}).encode(),
                      headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
                               'Idempotency-Key': str(uuid4())})
    events = []
    started = perf_counter()
    with urlopen(request, timeout=90) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith('data:'):
                events.append(json.loads(line[5:].strip()))
    if not events or events[-1]['type'] != 'completed':
        raise RuntimeError('Release demo request failed; inspect saved request state')
    elapsed = (perf_counter() - started) * 1000
    state = api('/requests/' + events[0]['request_id'], token)
    return {'request_id': state['request_id'], 'config_version': state['config_version'],
            'config_hash': state['config_hash'], 'state': state['state'], 'answer': state['answer'],
            'metrics': state['metrics'], 'observed_duration_ms': elapsed}


def main():
    argparse.ArgumentParser(description='Demonstrate baseline/candidate/rollback using three paid LLM requests').parse_args()
    token = user_token('alice')
    destination = ROOT / 'reports/release'
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    switch('baseline')
    dialogue = api('/dialogues', token, {'title': 'Демонстрация выпуска и отката'})['dialogue_id']
    need_restore = False
    try:
        for version in ('baseline', 'candidate', 'baseline'):
            if records:
                need_restore = True
                switch(version)
                if version == 'baseline':
                    need_restore = False
            before = api('/dialogues/' + dialogue + '/messages', token)['messages']
            record = ask(token, dialogue)
            if record['config_version'] != version + '-v1':
                raise RuntimeError('Unexpected effective configuration')
            after = api('/dialogues/' + dialogue + '/messages', token)['messages']
            if after[:len(before)] != before or len(after) != len(before) + 2:
                raise RuntimeError('Dialogue history was not preserved')
            record.update(history_before=len(before), history_after=len(after), history_preserved=True)
            records.append(record)
            proof = {'dialogue_id': dialogue, 'steps': records, 'completed': len(records) == 3,
                     'history_sha256': hashlib.sha256(json.dumps(after, ensure_ascii=False).encode()).hexdigest()}
            (destination / 'rollback.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print(version + ': ' + record['config_version'] + '; history preserved', flush=True)
    finally:
        if need_restore:
            switch('baseline')
    print('Saved reports/release/rollback.json; active configuration: baseline')


if __name__ == '__main__':
    main()
