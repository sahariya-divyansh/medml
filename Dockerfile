# Reproducible runtime for the pipelines. Data and artifacts are mounted, not baked in:
#   docker build -t medml .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" \
#       -v "$PWD/reports:/app/reports" medml ecg all
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app
# Dependencies first, so code changes do not invalidate this (large) layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 1000 medml && mkdir -p data artifacts reports \
    && chown -R medml /app
USER medml

ENTRYPOINT ["uv", "run", "--no-sync", "medml"]
CMD ["--help"]
