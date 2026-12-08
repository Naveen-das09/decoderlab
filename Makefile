.PHONY: install dev test lint seed web-build wheel docker

install:
	uv sync --extra dev --extra train --extra serve
	cd web && npm install

dev:
	@echo "Starting FastAPI backend on http://127.0.0.1:8000 (auto-serving built UI)..."
	uv run decoderlab serve --host 127.0.0.1 --port 8000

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

wheel: web-build
	rm -rf src/decoderlab/web_static src/decoderlab/seed_bundle dist
	cp -R web/dist src/decoderlab/web_static
	cp -R bundles/v1_seed src/decoderlab/seed_bundle
	uv build --no-sources
	rm -rf src/decoderlab/web_static src/decoderlab/seed_bundle

docker:
	docker compose up --build
