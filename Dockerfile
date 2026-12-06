# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.6.14 AS uv-bin

FROM python:3.12-slim AS builder
COPY --from=uv-bin /uv /uvx /bin/

ENV UV_SYSTEM_PYTHON=0 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_NO_CACHE=1

WORKDIR /app

# Install locked third-party dependencies before copying frequently changing source.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/
RUN uv build --wheel --out-dir /dist \
    && uv pip install --python /app/.venv/bin/python /dist/*.whl

FROM python:3.12-slim AS runtime

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

USER app:app
ENTRYPOINT ["python", "-m", "bond_engine.cli", "run"]
