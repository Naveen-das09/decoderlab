# Multi-stage lean CPU production image (PyTorch-free, Hugging Face Spaces & Render ready)

FROM node:22-slim AS web-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DECODERLAB_DB=/app/bundles/v1_seed/catalog.db \
    DECODERLAB_MODELS_DIR=/app/bundles/v1_seed/models \
    PORT=7860

RUN pip install --no-cache-dir uv && \
    useradd -m -u 1000 user

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY recipes/ ./recipes/
COPY bundles/v1_seed/ ./bundles/v1_seed/
COPY --from=web-builder /app/web/dist ./web/dist

# Install strictly core + [serve] (onnxruntime CPU, FastAPI, MCP) — ZERO PyTorch in production
RUN uv pip install --system --no-cache ".[serve]" && \
    chown -R user:user /app

USER user
EXPOSE 7860
CMD ["sh", "-c", "decoderlab serve --db ${DECODERLAB_DB} --static-dir /app/web/dist --host 0.0.0.0 --port ${PORT}"]
