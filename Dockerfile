FROM python:3.12.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --no-install-project
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
COPY . .
