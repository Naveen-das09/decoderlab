.PHONY: install dev test lint seed web-build docker

install:
	uv sync --extra dev --extra train --extra serve
	cd web && npm install

dev:
	@echo "Starting FastAPI backend on http://127.0.0.1:8000 (serving built UI if present)..."
	uv run decoderlab serve --db bundles/v1_seed/catalog.db --static-dir web/dist --host 127.0.0.1 --port 8000

test:
	uv run pytest -v
	cd web && npm run typecheck && npm test

lint:
	uv run ruff check src tests scripts
	uv run mypy src/decoderlab

seed:
	uv run python scripts/build_seed_bundle.py
	uv run decoderlab diagnose --db bundles/v1_seed/catalog.db --suite v1_flagship_seed --code bb72 --budget-us 100 --save
	uv run decoderlab diagnose --db bundles/v1_seed/catalog.db --suite v1_flagship_seed --code bb18 --budget-us 100 --save

web-build:
	cd web && npm run build

docker:
	docker compose up --build
