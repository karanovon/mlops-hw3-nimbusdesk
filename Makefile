.PHONY: up health down

up:
	docker compose up --build -d --wait

health:
	docker compose ps
	curl --fail --silent --show-error http://localhost:8000/health/ready
	@echo

down:
	docker compose down
