COMPOSE := $(shell docker compose version >/dev/null 2>&1 && echo docker compose || echo docker-compose)
CONFIG ?= baseline
CONCURRENCY ?= 4
export CONFIG
export REVISION := $(shell git rev-parse HEAD)
EXEC = $(COMPOSE) exec -T -e CONFIG=$(CONFIG) -e REVISION=$(REVISION) agent
.PHONY: up health seed test eval load down clean switch cli check
.env:
	sh deploy/env.sh
up: .env
	sh deploy/embedding.sh
	$(COMPOSE) build agent
	$(COMPOSE) up --no-build --wait
health:
	curl -fsS http://127.0.0.1:18080/health
	curl -fsS http://127.0.0.1:16687/api/services
seed:
	$(EXEC) python -m agent.external.store
test:
	uv run --frozen pytest -q
	uv run --frozen ruff check
	uv run --frozen pyright
check:
	$(EXEC) python -m scripts.regression
eval:
	$(EXEC) env RESULTS_DIR=reports/runs python -m scripts.bench eval
load:
	$(EXEC) env RESULTS_DIR=reports/runs python -m scripts.bench load --concurrency $(CONCURRENCY)
switch:
	$(COMPOSE) up --no-build --no-deps --wait --force-recreate agent
cli:
	$(EXEC) python -m scripts.client $(ARGS)
down:
	$(COMPOSE) down
clean:
	$(COMPOSE) down -v

.PHONY: score release
score:
	uv run --frozen python -m scripts.score
release: test check
