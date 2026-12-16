# RagFerret: self-hosted RAG retrieval + dashboard.
# Build:  docker build -t ghcr.io/razajahangir/ragferret:1 .
# Tests:  docker build --target test -t ragferret:test .
# The embedding model is NOT in the image: it is downloaded once into the /models volume.

ARG PYTHON_IMAGE=python:3.12-slim
ARG NODE_IMAGE=node:22-alpine

# ---------- dashboard: Vite/React SPA ----------
FROM ${NODE_IMAGE} AS dashboard
WORKDIR /src
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

# ---------- builder: resolve and install dependencies into /opt/venv ----------
FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

FROM builder AS builder-test
RUN uv sync --frozen --no-install-project

# ---------- base: the venv and the code only, non-root ----------
FROM ${PYTHON_IMAGE} AS base
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_DIR=/models \
    HF_HOME=/models/.huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin rag \
 && mkdir -p /models \
 && chown rag:rag /models
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY rag_service ./rag_service
COPY --from=dashboard /src/dist ./dashboard_dist
USER rag
VOLUME ["/models"]
EXPOSE 8080
# start-period: the local model loads in the background after the server starts (a few seconds).
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('HTTP_PORT', '8080') + '/health/ready', timeout=4)"]
CMD ["python", "-m", "rag_service", "serve"]

# ---------- test: base + dev dependencies + tests ----------
FROM base AS test
COPY --from=builder-test /opt/venv /opt/venv
COPY pyproject.toml ./
COPY tests ./tests
CMD ["pytest", "-v", "-p", "no:cacheprovider"]

# ---------- runtime (default target, last on purpose: `docker build .` builds this) ----------
FROM base AS runtime
