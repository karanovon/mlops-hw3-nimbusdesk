import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from app.benchmark.common import chat, manifest, new_dialogue, save
from app.benchmark.sandbox import Sandbox
from app.metrics import summarize_load

MIX = [
    'Здравствуйте!',
    'Какой сейчас тариф нашей организации?',
    'Разрешён ли один файл 800 МиБ на Team?',
    'Есть ли сейчас массовая проблема загрузки у нас?',
    'Как долго хранится корзина на Team?',
    'Проверь статус моего обращения T100.',
]


async def load(args):
    if args.concurrency not in {1, 4, 8}:
        raise ValueError('concurrency must be 1, 4 or 8')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    directory = Path(args.output) / f'load-{args.config}-c{args.concurrency}-{stamp}-{uuid4().hex[:6]}'
    snapshot = manifest(args.config)
    snapshot.update(concurrency=args.concurrency, measured_requests=30, warmup_requests=3, mixture=MIX,
                    timing='HTTP SSE POST to terminal event; excludes dialogue creation; throughput wall includes creation')
    save(directory / 'manifest.json', snapshot)
    with Sandbox(args.config, directory / 'service') as sandbox:
        async with httpx.AsyncClient(base_url=sandbox.url, timeout=100, trust_env=False,
                                     limits=httpx.Limits(max_connections=40)) as client:
            async def request(index):
                question = MIX[index % len(MIX)]
                dialogue = await new_dialogue(client, sandbox, 'alice', 'Нагрузка')
                return await chat(client, sandbox, 'alice', dialogue, question)

            warmup = [await request(index) for index in range(3)]
            save(directory / 'warmup.json', warmup)
            slots = asyncio.Semaphore(args.concurrency)

            async def measured(index):
                async with slots:
                    started = perf_counter()
                    try:
                        row = await request(index)
                    except httpx.HTTPError as error:
                        row = {'state': 'transport_error', 'answer': '', 'request': {},
                               'harness_error': type(error).__name__, 'observed_first_text_ms': None,
                               'observed_duration_ms': None,
                               'infrastructure_attempt_ms': (perf_counter() - started) * 1000}
                    row['index'] = index
                    save(directory / f'request-{index:02}.json', row)
                    print(f'{index + 1}/30 state={row["state"]}', flush=True)
                    return row

            started = perf_counter()
            rows = await asyncio.gather(*(measured(i) for i in range(30)))
            elapsed = perf_counter() - started
    summary = summarize_load(rows, elapsed)
    summary.update(config=args.config, concurrency=args.concurrency,
                   generation_cost_usd=sum(r['request'].get('metrics', {}).get('estimated_cost', {}).get('amount') or 0 for r in rows),
                   warmup_cost_usd=sum(r['request'].get('metrics', {}).get('estimated_cost', {}).get('amount') or 0 for r in warmup),
                   cost_complete=all(r['request'].get('metrics', {}).get('usage_complete', False) for r in rows))
    save(directory / 'summary.json', summary)
    print(f'Artifacts: {directory}', flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=['baseline', 'candidate'], default='baseline')
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--output', default='/app/reports/runs')
    asyncio.run(load(parser.parse_args()))
