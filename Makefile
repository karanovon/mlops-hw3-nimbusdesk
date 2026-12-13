.PHONY: up health down

up: init
	docker compose up --build -d --wait

health:
	docker compose ps
	curl --fail --silent --show-error http://localhost:8000/health/ready
	@echo
	curl --fail --silent --show-error http://localhost:8001/health/ready
	@echo
	docker compose run --rm --no-deps app python -m app.check_llm_access

down:
	docker compose down

.PHONY: seed
seed:
	docker compose run --rm --no-deps app python -m domain.seed
	docker compose run --rm --no-deps app python -m app.knowledge.ingest
	docker compose run --rm --no-deps app python -m app.storage.bootstrap

.PHONY: test
test:
	docker compose run --rm --no-deps app python -m pytest -q -o cache_dir=/tmp/pytest-cache tests

.PHONY: init
init:
	python3 tools/init_env.py

.PHONY: index
index:
	docker compose run --rm --no-deps app python -m app.knowledge.indexing

.PHONY: memory-index
memory-index:
	docker compose run --rm --no-deps app python -m app.memory.reindex

CONFIG ?= baseline
CONCURRENCY ?= 4
SPLIT ?= eval
REPEATS ?= 2
CASE ?=

.PHONY: eval load clean release-check
eval:
	mkdir -p reports/runs
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/reports:/app/reports" app python -m app.benchmark.evaluate --config "$(CONFIG)" --split "$(SPLIT)" --repeats "$(REPEATS)" $(if $(CASE),--case "$(CASE)",)

load:
	mkdir -p reports/runs
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/reports:/app/reports" app python -m app.benchmark.load --config "$(CONFIG)" --concurrency "$(CONCURRENCY)"

release-check:
	mkdir -p reports/release reports/traces
	docker compose run --rm --no-deps --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/reports:/app/reports" -e NIMBUS_TRACE_EXPORT_DIR=/app/reports/traces app python -m pytest -q -o cache_dir=/tmp/pytest-cache --junitxml=/app/reports/release/pytest.xml tests
	python3 tools/finalize_submission.py --record-checks

clean:
	docker compose down --volumes --remove-orphans
