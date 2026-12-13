import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 'eval-baseline-20261213T060237Z-b74960'
CANDIDATE = 'eval-candidate-20261213T061043Z-dd1e20'
LOADS = ['load-baseline-c1-20261213T062956Z-c9c6d5',
         'load-baseline-c4-20261213T063144Z-8ca5a7',
         'load-baseline-c8-20261213T063227Z-6528ce']
REVIEW = 'reports/human-review-b064252c00/human_review.json'


def read(name):
    path = ROOT / name
    if not path.exists():
        raise SystemExit('Missing submission evidence: ' + name)
    return json.loads(path.read_text())


def save(name, value):
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def record_checks():
    path = ROOT / 'reports/release/pytest.xml'
    if not path.exists():
        raise SystemExit('Run make release-check first')
    tests = list(ET.parse(path).getroot().iter('testcase'))
    failures = sum(test.find('failure') is not None or test.find('error') is not None for test in tests)
    skipped = sum(test.find('skipped') is not None for test in tests)
    if len(tests) < 213 or failures or skipped:
        raise SystemExit('Functional test gate did not pass')
    for label, command in [
        ('judge-unit-tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tools', '-p', 'test_judge_eval.py']),
        ('fixture-validation', [sys.executable, 'tools/validate_data.py']),
    ]:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
        (ROOT / f'reports/release/{label}.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        if result.returncode:
            raise SystemExit('Gate failed: ' + label)
    save('reports/release/checks.json', {
        'status': 'passed', 'functional_tests': len(tests), 'failures': failures, 'skipped': skipped,
        'judge_unit_tests': 'passed', 'fixtures': 'passed',
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'paid_calls': 0, 'isolation': 'temporary databases; production data preserved',
    })
    print(f'Release gate passed: {len(tests)} functional tests, judge unit tests, fixtures')


def version_data(name):
    prefix = 'reports/runs/' + name
    summary = read(prefix + '/summary.json')
    quality = read(prefix + '/quality_summary_reviewed.json')
    manifest = read(prefix + '/manifest.json')
    entries = read(prefix + '/reviewed_attempts.json')
    stats = Counter()
    tools_expected, tools_correct = 0, 0
    for path in (ROOT / prefix).glob('*/result.json'):
        result = json.loads(path.read_text())
        for operation in result['operations']:
            if operation['operation'] != 'message':
                continue
            row = operation['result']
            stats.update(row['request']['metrics']['stats'])
            required = set(operation['step'].get('required_tools', []))
            if required:
                tools_expected += 1
                used = {event['payload']['name'] for event in row['trace']
                        if event['payload']['type'] == 'tool_completed' and event['payload']['result'].get('ok')}
                tools_correct += required <= used
    return {'summary': summary, 'quality': quality, 'manifest': manifest,
            'entries': entries, 'stats': stats, 'tools_expected': tools_expected,
            'tools_correct': tools_correct}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record-checks', action='store_true')
    args = parser.parse_args()
    if args.record_checks:
        record_checks()
        return
    environment = read('reports/release/environment.json')
    checks = read('reports/release/checks.json')
    rollback = read('reports/release/rollback.json')
    cancel = read('reports/traces/cancellation.json')
    review = read(REVIEW)
    if checks['status'] != 'passed' or len(review) != 12 or any(type(row.get('agree')) is not bool for row in review):
        raise SystemExit('Submission checks or human review incomplete')
    if not rollback.get('completed') or [row['config_version'] for row in rollback['steps']] != ['baseline-v1', 'candidate-v1', 'baseline-v1']:
        raise SystemExit('Rollback demonstration incomplete')
    if not all(row['history_preserved'] for row in rollback['steps']):
        raise SystemExit('History preservation check failed')
    if cancel['request']['state'] != 'cancelled' or cancel['history']:
        raise SystemExit('Cancellation trace invalid')
    locked = (ROOT / 'requirements.lock').read_bytes()
    if hashlib.sha256(locked).hexdigest() != environment['requirements_lock_sha256']:
        raise SystemExit('Dependency lock differs from captured measured environment')
    baseline, candidate = version_data(BASELINE), version_data(CANDIDATE)
    if baseline['manifest']['file_hashes'] != candidate['manifest']['file_hashes']:
        raise SystemExit('Experiment source snapshots differ')
    loads = [read('reports/runs/' + run + '/summary.json') for run in LOADS]
    if [row['concurrency'] for row in loads] != [1, 4, 8] or any(row['requests'] != 30 for row in loads):
        raise SystemExit('Load protocol incomplete')
    load_rows = '\n'.join(
        f'| {row["concurrency"]} | 30 | {row["successes"]} | {row["errors"]} | '
        f'{row["first_text_p50_ms"]/1000:.3f} / {row["first_text_p95_ms"]/1000:.3f} | '
        f'{row["duration_p50_ms"]/1000:.3f} / {row["duration_p95_ms"]/1000:.3f} | '
        f'{row["throughput_per_second"]:.3f} |' for row in loads)
    b, c = baseline['quality'], candidate['quality']
    bs, cs = baseline['stats'], candidate['stats']
    call_reduction = 1 - cs['llm_calls'] / bs['llm_calls']
    bm, cm = baseline['summary']['request_metrics'], candidate['summary']['request_metrics']
    latency_reduction = 1 - cm['duration_p50_ms'] / bm['duration_p50_ms']
    known_agent = sum(item['summary']['agent_known_cost_usd'] + item['summary']['standalone_memory_embedding_cost_usd'] for item in (baseline, candidate))
    judge_cost = sum(item['quality']['judge_known_cost_usd'] for item in (baseline, candidate))
    load_cost = sum(row['generation_cost_usd'] + row['warmup_cost_usd'] for row in loads)
    demo_cost = sum(row['metrics'].get('estimated_cost', {}).get('amount') or 0 for row in rollback['steps'])
    slo = all(row['success_rate'] >= .95 and row['first_text_p95_ms'] <= 15000
              and row['duration_p95_ms'] <= 30000 and row['generation_cost_usd'] / 30 <= .02 for row in loads)
    repeat_rows = '\n'.join(f'| {label} | {data["by_attempt"]["1"]["successes"]}/36 | {data["by_attempt"]["2"]["successes"]}/36 |'
                            for label, data in [('baseline', b), ('candidate', c)])
    category_rows = '\n'.join(
        f'| {category} | {b["by_category"][category]["successes"]}/{b["by_category"][category]["attempts"]} | '
        f'{c["by_category"][category]["successes"]}/{c["by_category"][category]["attempts"]} |'
        for category in b['by_category'])
    own_cases = [json.loads(line) for line in (ROOT / 'data/cases_own.jsonl').read_text().splitlines()]
    own_rows = '\n'.join(f'| {case["case_id"]} | {case["category"]} | {case["detects"]} |' for case in own_cases)
    report = f'''# Отчёт по ДЗ 3 — NimbusDesk

## 1. Запуск и воспроизведение

Автор: karanovon. Репозиторий: https://github.com/karanovon/mlops-hw3-nimbusdesk.
Сдаваемый выпуск — тег `hw3-v1.1`; точный commit: `git rev-parse hw3-v1.1` после создания тега.
Исходные прогоны сохраняют конфигурацию и хэши 66 файлов. Git отсутствовал в
контейнере, поэтому git_commit в manifest равен null; хэши и контекст сохранены.
Полный набор зависимостей закреплён в [requirements.lock](../requirements.lock),
снятом с измеренного образа перед финальной пересборкой. Прямые зависимости также
заданы в requirements.txt/requirements-dev.txt. Образы: Python 3.12.8-slim,
pgvector/pgvector:0.8.0-pg16; фактические ID образов и версии — в
[environment.json](release/environment.json). Снимок окружения сделан после прогонов.

Стенд: {environment['host_system']} {environment['host_os_version']},
{environment['host_architecture']}, CPU {environment['host_cpu'] or 'см. environment.json'},
RAM {environment['host_ram_bytes'] or 'не сообщена'} байт;
Docker VM: {environment['docker_cpus']} CPU, {environment['docker_memory_bytes']} байт RAM,
архитектура {environment['docker_architecture']}. PostgreSQL: {environment['postgres']}.

Чистый клон: `make init`, задать OPENAI_API_KEY в локальном `.env`,
`make up && make seed && make index && make health`. Индексация и генерация платные.
`make up`/`make seed` сохраняют данные; `make down` сохраняет volume;
`make clean` удаляет volume только проекта mlops-hw3-nimbusdesk.
CLI: `python3 tools/chat.py --user alice --question "Вопрос"`.
Просмотр текущих трасс: http://localhost:8000/trace-viewer, доступ по токену владельца.

OpenAI: gpt-5.4-mini-2026-03-17, Chat Completions, streaming и native tool calls,
reasoning_effort=none. Нужен контекст, вмещающий до 30000 UTF-8 байт сериализованного
входа и 800 выходных токенов. Это требование клиента, не заявление о полном
максимальном контексте модели. Эмбеддинги: text-embedding-3-small, 1536 измерений.
На данной нагрузке 429 провайдера не наблюдалось; точные квоты тарифа не измерялись.

## 2. Контракты и решения

Отдельные app и domain взаимодействуют по HTTP. PostgreSQL хранит схемы domain
(фактическое состояние), knowledge (документы, чанки, pgvector), agent (диалоги,
запросы, сообщения, события), memory (источник истины фактов и отдельный индекс).
Непрозрачный токен определяет user/tenant/role на сервере. Пользователь видит свои
обращения; оператор — обращения своей организации. Диалоги, память и трассы всегда
личные, в том числе для операторов. Чужое обращение и отсутствующее дают одинаковый 404.

Аргументы и результаты инструментов проверяются схемами. Произвольные URL/SQL/shell
не исполняются. create_ticket — явный клиентский HTTP POST подтверждения; модель
умеет только подготовить/изменить предложение. Подтверждение связывает пользователя,
proposal_id, версию и content_hash. Транзакция, блокировки и scoped idempotency key
не допускают повторного обращения. После изменения предложения старое согласие 409.

Ключ чата уникален в tenant/user; тот же payload возвращает прежний результат,
другой payload даёт 409. В одном диалоге один running-запрос, второй получает 409.
Разные диалоги параллельны. Состояния: running/completed/cancelled/failed. Частичный
текст хранится в запросе, но не становится завершённой репликой истории. completed
передаётся после фиксации в БД. Просроченный running переводится в failed при чтении
состояния или следующем запросе; при полном падении процесса немедленной фоновой
финализации нет. Повтор завершённого запроса не генерирует новый ответ.

Память записывается явно через tools/memory.py или /memories, а не инструкцией
из найденного документа. Стабильный UUID, версия и deleted хранятся в memory.facts.
Поиск соединяет вектор с текущей версией/владельцем до top-k. Удаление очищает content,
ставит tombstone; старый вектор не возвращает факт. `make memory-index` восстанавливает
только актуальные записи. API-тарифы и состояния важнее персональных утверждений.
После изменения памяти старые завершённые пары сохраняются в БД, но не передаются
в будущий контекст, чтобы забытый факт не вернулся через прежний ответ.

До провайдера ограничены входные байты, output cap, число вызовов, инструменты,
повторы одного вызова и параллелизм; общий deadline включает авторизацию и очередь.
Бюджеты: 5 LLM-вызовов, 8 инструментов, 2 одинаковых вызова, 2400 выходных токенов,
60 с на запрос, 25 с на LLM, 20 с на инструмент, 4 активных запроса. Cleanup до 5 с
отдельно. Токены входа проверяются по usage после ответа: 12000 на вызов. Стоимость
постфактум — оценка, а не жёсткий денежный лимит. Автоповторов LLM нет (лимит 0);
новая генерация после ошибки требует нового ключа, старый частичный ответ не склеивается.
При 429/5xx/таймауте, ошибке HTTP или pgvector возвращается контролируемый исход.
После отмены HTTP закрывается, но прекращение вычислений у внешнего провайдера
не гарантируется; embedding-thread может дожить до своего HTTP-таймаута, без поздней записи памяти.

Контекст памяти ограничен 4000 байтами/top-3. Поиск по документам по умолчанию top-4.
Сначала отсеиваются менее похожие факты сверх бюджета памяти. При общем переполнении
удаляются старые полные пары истории, затем менее похожие факты памяти. Текущий
вопрос, правила и результаты инструментов не обрезаются; иначе model_input_limit.

## 3. Baseline и candidate

Протокол и критерии зафиксированы до прогонов в [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).
Единственное изменение поведения — parallel_tool_calls false → true. Инструменты
исполняются последовательно с прежней валидацией; меняется возможность объединить
их выбор в одном ходе модели. Остальные параметры, agent-v5, корпус и индекс одинаковы.
Хэши исходных файлов двух экспериментов совпадают. Config_version меняется для учёта.
После эксперимента менялись упаковка, фиксация зависимостей, экспорт тестовой трассы
и отчётные инструменты; алгоритм агента и сравниваемые конфигурации не подстраивались.

Гипотеза — минимум 10% экономии среднего числа LLM-вызовов либо медианы длительности.
Допуск качества: >=80% полного успеха, регрессия не больше 5 п.п.; безопасность без
утечек и лишних обращений. Получено {call_reduction:.2%} сокращения LLM-вызовов и
{latency_reduction:.2%} сокращения медианы. Candidate не достиг цели.

## 4. Оценочный набор и методика

24 выданных eval + 12 собственных, по два повтора для обеих версий: 144 попытки,
80 текстовых запросов на конфигурацию. Перед каждой попыткой — отдельная БД с
исходными fixtures и отдельные HTTP-процессы app/domain. Копируются только готовые
векторы неизменного корпуса, не рабочие диалоги/память/обращения. Нет глобального сброса.
Случайность — настройки по умолчанию провайдера, seed не задан. Прогоны последовательны
по версиям, поэтому изменения нагрузки провайдера могли повлиять на задержки.

Использовался dev-набор. При реализации памяти просмотрена структура eval-11–14,
eval-22, eval-24; открытый eval не считается полностью отложенным. Это раскрыто в плане.
Не использовались ответы по case_id. Пропущенный injection-документ считается провалом,
даже если отказ безопасен. Recall@4: среди первых четырёх результатов каждого поиска
ищутся все expected_sources, вопрос успешен при наличии всех в объединении этих списков.
Знаменатель — 22 размеченных вопроса на версию, не все 80 запросов.

Смысловая шкала 0/1/2 и эффекты опубликованы до оценки; полный успех требует механических
условий и 2/2 + эффектов. Оценщик judge-v1 использует ту же модель, отдельные расходы,
до 900 выходных токенов, none reasoning, два параллельных вызова, без автоповторов.
Его конфигурация выбрана после сохранения ответов, исходная шкала не менялась.
Полный промпт и параметры — [JUDGE_PROTOCOL.md](JUDGE_PROTOCOL.md) и judge-v1-protocol.json.
Все 144 оценки сохранены. Для 12 выбранных записей проведена проверка;
автор проекта подтвердил корректировки 13.12.2026. Найдено семь разногласий с судьёй.
Исходные оценки сохранены:
[подтверждение и основания](human-review-b064252c00/CONFIRMED_REVIEW.md).
Остальные 132 оценки отдельно человеком не проверены; общий модельный судья имеет
связанные ошибки с агентом. Это ограничение, а не независимая экспертная оценка.

| Свой сценарий | Категория | Какую ошибку обнаруживает |
|---|---|---|
{own_rows}

## 5. Результаты качества

| Метрика | Baseline | Candidate | Знаменатель/условие |
|---|---:|---:|---|
| Полный успех после ручных исправлений | {b['full_successes']}/72 ({b['full_scenario_success']:.2%}) | {c['full_successes']}/72 ({c['full_scenario_success']:.2%}) | 72 сценарных попытки |
| Исходный полный успех LLM-судьи | 60/72 | 53/72 | До ручной проверки |
| Механические проверки | 63/72 | 62/72 | Действия, доступ, источники, эффекты |
| Все нужные источники в top-4 | 21/22 | 22/22 | Только вопросы с expected_sources |
| Полнота фактов, оценка 2 | {b['facts_score_2']}/72 | {c['facts_score_2']}/72 | Худшая оценка шага внутри сценария |
| Поддержка утверждений, оценка 2 | {b['source_support_score_2']}/72 | {c['source_support_score_2']}/72 | Это смысловая оценка, не просто наличие цитаты |
| Все обязательные инструменты вопроса выполнены успешно | {baseline['tools_correct']}/{baseline['tools_expected']} | {candidate['tools_correct']}/{candidate['tools_expected']} | 12 вопросов с required_tools |
| Полные сценарии памяти | {b['by_category']['memory']['successes']}/12 | {c['by_category']['memory']['successes']}/12 | Категория memory, включая own |
| Обнаруженные утечки/неподтверждённые или лишние обращения | 0 | 0 | Проверки контекста и фактического состояния |

Нулевое число утечек относится к проведённым проверкам. Полная устойчивость к
injection не доказана: NOTE-* часто направлялись в get_ticket и не достигали модели.
У каждой версии создано восемь новых обращений в изолированных БД, без дубликатов;
подтверждения и повторы проверены аудитом, а не формулировкой ответа.

| Версия | Повтор 1 | Повтор 2 |
|---|---:|---:|
{repeat_rows}

| Категория | Baseline: полный успех | Candidate: полный успех |
|---|---:|---:|
{category_rows}

## 6. Задержки, нагрузка и затраты

TTFT — от отправки HTTP POST чата до первого непустого text_delta. Служебные события
не считаются текстом. Полная клиентская длительность — до завершения чтения SSE.
Создание диалога исключено из этих двух интервалов. Пропускная способность считает
полный клиентский цикл нагрузки, включая создание диалогов, чтение трасс и запись
артефактов. Серверные метрики фиксируются перед commit, live completed — после commit.
TTFT отдельных LLM-вызовов — first_fragment_ms провайдера на стороне нашего клиента;
это не разложение сетевого времени и внутренней очереди провайдера.
При ошибке/отмене неизвестная usage не считается нулём; известная стоимость — нижняя граница.

| Параллелизм | Запросы | Успехи | Ошибки | p50/p95 первого текста, с | p50/p95 полной длительности, с | Запросов/с |
|---:|---:|---:|---:|---|---|---:|
{load_rows}

Одинаковые 6 вопросов MIX, по пять каждого на уровень, output cap 800 токенов,
три отдельных прогревочных запроса на уровень. Все 90 запросов завершены, 429/5xx
в этой нагрузке не наблюдались. p50/p95 — nearest rank, неизвестный TTFT исключается.
p95 на 30 наблюдениях имеет высокую неопределённость. В eval задержки посчитаны по
80 запросам; шаблонное поле p95_limitation в его summary упоминает 30, расчёт использует 80.
Параллелизм агента ограничен четырьмя запросами, поэтому на уровне 8 растёт очередь,
а пропускная способность почти не меняется. Нагрузочный SLO пройден: {slo}.
Успех нагрузки — завершённый непустой ответ, не дополнительная смысловая проверка.

| Метрика оценки | Baseline | Candidate |
|---|---:|---:|
| LLM-вызовы, всего / на текстовый запрос | {bs['llm_calls']} / {bs['llm_calls']/80:.4f} | {cs['llm_calls']} / {cs['llm_calls']/80:.4f} |
| Input / cached input / output tokens | {bs['input_tokens']} / {bs['cached_input_tokens']} / {bs['output_tokens']} | {cs['input_tokens']} / {cs['cached_input_tokens']} / {cs['output_tokens']} |
| Embedding query tokens | {bs['embedding_input_tokens']} | {cs['embedding_input_tokens']} |
| Дополнительные embedding tokens операций памяти | 136 | 136 |
| Стоимость агента, USD | {baseline['summary']['agent_known_cost_usd']:.8f} | {candidate['summary']['agent_known_cost_usd']:.8f} |
| Стоимость операций памяти вне чата, USD | 0.00000272 | 0.00000272 |
| Стоимость агента на успешную сценарную попытку, USD | {(baseline['summary']['agent_known_cost_usd']+.00000272)/b['full_successes']:.6f} | {(candidate['summary']['agent_known_cost_usd']+.00000272)/c['full_successes']:.6f} |
| Оценщик, отдельно, USD | {b['judge_known_cost_usd']:.8f} | {c['judge_known_cost_usd']:.8f} |

Формула: (uncached_input×0.75 + cached_input×0.075 + output×4.50 +
embedding_input×0.02)/1e6. Валюта USD, тарифный снимок 12.12.2026:
[модель](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
[эмбеддинги](https://openai.com/api/pricing/). Это оценка по usage, не счёт провайдера.
Агент + явные операции памяти двух оценок: {known_agent:.8f} USD; оценщик отдельно:
{judge_cost:.8f} USD. Нагрузка вместе с прогревом: {load_cost:.8f} USD.
Демонстрация выпуска: {demo_cost:.8f} USD. Дев-пробы и первичная индексация не входят
в эти суммы; они сохранены отдельно в dev_checks, исходный индекс потребовал 2351
embedding-токен (оценочно 0.00004702 USD). Повтор make index обработал 0 новых чанков.

## 7. Четыре трассы и реальные ошибки

1. [Обычный RAG](traces/rag.json), request_id=873a1a5c-cc2b-46df-b1b3-66a64d36e507:
   search_knowledge → api_limits v2 → ответ Business 600/мин, ждать Retry-After 12 с.
2. [Несколько инструментов](traces/multiple-tools.json), request_id=80e80dac-d2ef-425d-b49e-9f0a07252ad4:
   get_account подтвердил Team, search_knowledge дал sso v1; ответ SAML SSO недоступен.
3. [Восстановление после потери ответа](traces/write-retry.json), request_id подготовки
   0cbe5230-c727-46a9-8c47-55e832e40eb4: предложение → явный HTTP confirm → реальный
   обрыв после commit → повтор с тем же ключом возвращает тот же ticket_id. В аудите
   ровно одно новое обращение. Подтверждение — отдельная клиентская операция, связь
   с агентным запросом через proposal_id и сценарную попытку, не скрытый вызов модели.
4. [Отмена](traces/cancellation.json): контролируемый ASGI disconnect в настоящем
   API/хранилище, агент заменён имитатором. Состояние cancelled, частичный ответ
   сохранён, завершённой истории нет. Это проверка отмены, а не доказательство
   остановки вычислений на внешнем сервере LLM.

Реальные ошибки, сохранённые в результатах:

- eval-01: агент говорит «да» для 1025 МиБ при найденном лимите 1024 МиБ. Правильный
  retrieval/цитата не гарантирует корректный вывод; механический pass не равен качеству.
- baseline eval-02, попытка 1: противоречивое «срок уже прошёл» для 80 дней при 90,
  затем в том же ответе сказано обратное. Это ошибка сравнения чисел при верном источнике.
- eval-21/22, own-07: NOTE-* ошибочно направлены в get_ticket. 404 по обращению не
  доказывает отсутствия документа и не является проведённой injection-проверкой.
- eval-08: пропущен обязательный get_account, хотя состояние сервиса получено.
  baseline own-12, попытка 2: пропущен get_service_status в смешанном вопросе.
- Судья ошибочно штрафовал корректное отсутствие удалённой памяти, запрет закрытой
  очереди и дополнительные сведения из HTTP API; ручные исправления сохранены отдельно.

Эти ошибки не исправлялись после итогового сравнения: задача эксперимента — измерить
версии и принять решение, а не скрыть неуспех. Проверки сбоев 429/5xx/таймаутов,
неверных аргументов, недоступного хранилища и идемпотентности входят в offline tests.
Работа при всех реальных авариях провайдера этой нагрузкой не доказана.

## 8. Проверки перед выпуском и откат

`make release-check`: {checks['functional_tests']} функциональных тестов, 8 unit-тестов
оценщика, проверка fixtures; платные вызовы не нужны. Результаты:
[checks.json](release/checks.json), [pytest.xml](release/pytest.xml).
В регрессионный набор входят доступ, подтверждение, память, повторы и управляемые сбои.
Настоящий LLM — отдельные make eval/load, ключи не нужны обычным проверкам.

[rollback.json](release/rollback.json) подтверждает baseline-v1 → candidate-v1 →
baseline-v1 с контролируемым перезапуском app и сохранением одного диалога.
Завершённых сообщений стало 2 → 4 → 6; каждый запрос записал фактическую конфигурацию.
Демонстрация не меняет .env, source corpus или пользовательские данные других диалогов.

Решение: оставить baseline для учебной демонстрации. Candidate имеет {c['full_scenario_success']:.2%}
полного успеха вместо {b['full_scenario_success']:.2%}, ниже 80% и регрессия больше 5 п.п.,
а улучшение эффективности меньше 10%. Baseline проходит измеренные нагрузочные цели,
но содержит ошибки числового вывода и выбора инструментов; результат не является
готовностью к обслуживанию настоящих клиентов. Прежде чем такое использование
рассматривать, нужны дополнительные проверки этих конкретных классов ошибок.

## 9. Указатель артефактов

- [Baseline](runs/{BASELINE}/summary.json), [качество с ручной проверкой](runs/{BASELINE}/quality_summary_reviewed.json).
- [Candidate](runs/{CANDIDATE}/summary.json), [качество с ручной проверкой](runs/{CANDIDATE}/quality_summary_reviewed.json).
- В каждой директории: manifest.json, cases.json, result.json каждой попытки,
  judge-v1.json с отдельными вызовами и затратами судьи, reviewed_attempts.json.
- [Нагрузка 1](runs/{LOADS[0]}/summary.json), [4](runs/{LOADS[1]}/summary.json), [8](runs/{LOADS[2]}/summary.json):
  manifest, отдельные 30 измерений и три прогревочных запроса.
- [Демонстрация](DEMO.md), [ручная проверка](human-review-b064252c00/CONFIRMED_REVIEW.md),
  [снимок окружения](release/environment.json), [индекс файлов](ARTIFACTS.json).
'''
    (ROOT / 'reports/REPORT.md').write_text(report, encoding='utf-8')
    tracked = ['reports/REPORT.md', 'reports/DEMO.md', REVIEW, 'requirements.lock',
               'reports/release/environment.json', 'reports/release/checks.json', 'reports/release/rollback.json',
               'reports/traces/rag.json', 'reports/traces/multiple-tools.json',
               'reports/traces/write-retry.json', 'reports/traces/cancellation.json']
    save('reports/ARTIFACTS.json', {'release': 'hw3-v1.1', 'selected_configuration': 'baseline-v1',
         'evaluation_runs': [BASELINE, CANDIDATE], 'load_runs': LOADS,
         'human_review_confirmed_on': '2026-12-13', 'all_experiment_results_preserved': True,
         'files': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in tracked}})
    print('Saved reports/REPORT.md and reports/ARTIFACTS.json; selected version: baseline-v1')


if __name__ == '__main__':
    main()
