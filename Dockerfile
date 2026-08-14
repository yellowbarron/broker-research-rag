# Application image for the RAG stack — shared by the `web` (gunicorn) and `worker` (celery)
# services in docker-compose.yml. Docling is included because the Ingestion Center runs the
# parse pipeline in a background thread *inside the web process* (see apps/ingestion/views.py),
# so the read path and the write path both live in this one image.
FROM python:3.12-slim

# - PYTHONUNBUFFERED: logs stream immediately (no buffering) — important behind gunicorn/celery.
# - UV_*: install into the project .venv, copy (not hardlink, safe across bind mounts), and
#   compile bytecode so cold-start import time is lower. Never download a managed interpreter —
#   the slim image already ships CPython 3.12.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

# System libraries Docling's layout/vision models pull in at runtime (OpenMP for torch/onnxruntime,
# libGL + glib for the OpenCV-backed image ops). Kept to the minimum that lets the wheels import.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pinned uv (matches the version this lockfile was produced with) for reproducible installs.
COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /uvx /bin/

WORKDIR /app

# Install dependencies first, in their own layer, so edits to app code don't re-run the (heavy,
# Docling/torch-dominated) install. This is a "virtual" project (no build-system in pyproject),
# so `uv sync` installs only the dependencies, never the app itself — app code is imported from
# /app at runtime. --frozen fails loudly if uv.lock is out of date; --no-dev drops pytest/ruff.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group ingestion

# App source. pdf_doc/ and media/ are bind-mounted at runtime (see compose) and excluded here
# via .dockerignore, so the corpus never bloats the image.
COPY . .

EXPOSE 8000

# Default command is the web server; the worker service overrides it in compose. gunicorn is a
# production WSGI server (unlike `runserver`) — 3 workers, generous timeout for slow LLM synthesis.
CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "3", \
     "--timeout", "180", \
     "--graceful-timeout", "30"]
