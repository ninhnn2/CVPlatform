# Single-machine workflow (no Docker). `make install` once, then `make run`.
PY := .venv/bin/python
NPM := PATH=$(CURDIR)/.venv/bin:$$PATH npm --prefix frontend
TORCH_INDEX ?= https://download.pytorch.org/whl/cu130

.PHONY: install ui run start stop dev-ui worker test demo-data up down

install:            ## Python 3.12 + Node 22 env in ./.venv, all dependencies, built UI
	conda create -y -p ./.venv -c conda-forge --override-channels python=3.12 nodejs=22
	$(PY) -m pip install torch torchvision --index-url $(TORCH_INDEX)
	$(PY) -m pip install -r training_engine/requirements.txt -r backend/requirements.txt -r ai_providers/requirements.txt
	$(NPM) ci --no-audit --no-fund
	$(MAKE) ui

ui:                 ## Build the React app into frontend/dist (served by the API server)
	$(NPM) run build

run:                ## API + UI on http://localhost:8000 (SQLite, local job launcher)
	$(PY) -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

start:              ## Same server in the background (log: storage/logs/server.log); `make stop` ends it
	scripts/serve.sh start

stop:
	scripts/serve.sh stop

dev-ui:             ## Vite dev server with hot reload on http://localhost:5173 (needs `make run`)
	$(NPM) run dev

worker:             ## Celery worker (only with JOB_LAUNCHER=celery and a Redis server)
	$(PY) -m celery -A workers.celery_app worker --concurrency 1 --loglevel info

test:               ## Unit + integration + end-to-end tests
	$(PY) -m pytest -q

demo-data:          ## CIFAR-10 subset as class folders in storage/imports/cifar10-mini
	$(PY) scripts/make_demo_dataset.py --out storage/imports/cifar10-mini --per-class 600

up:                 ## Full Docker stack on http://localhost:8080
	docker compose up -d --build

down:
	docker compose down
