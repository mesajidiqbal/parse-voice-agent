# Multi-stage image for the Luma Bistro voice agent (FastAPI + Pipecat).
#
#   build: docker build -t parse-voice-agent:latest .
#   run:   docker run --env-file .env -p 7860:7860 parse-voice-agent:latest
#
# A call does connect from a browser on the Docker host: verified end to end,
# audio both directions. A browser on a DIFFERENT machine will not — see
# "Running it in Docker" in the README for the ICE reason and the measurement.

# --- Stage 1: base image with uv -------------------------------------------

FROM python:3.13-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# --- Stage 2: dependencies --------------------------------------------------
#
# Deps resolve from the lockfile alone, so this layer is cached against
# pyproject.toml + uv.lock and is untouched by application edits.
# --no-install-project: the project itself is added in the runtime stage as
# source on PYTHONPATH, which keeps a code change off this layer entirely.

FROM base AS deps

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock,readonly \
    uv sync --frozen --no-dev --no-install-project

# --- Stage 3: runtime -------------------------------------------------------

FROM base AS runtime

LABEL org.opencontainers.image.title="parse-voice-agent" \
      org.opencontainers.image.description="Luma Bistro restaurant reservation voice agent"

RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --shell /bin/bash appuser

COPY --from=deps /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# src/ layout, so PYTHONPATH points at src and imports stay `voice_agent.*`.
COPY --chown=appuser:appgroup src/ /app/src/
ENV PYTHONPATH=/app/src

# LOG_FILE defaults to logs/agent.log, relative to WORKDIR. logging_setup
# mkdirs the parent, but only if the parent is writable by a non-root user.
RUN mkdir -p /app/logs && chown appuser:appgroup /app/logs

# Pipecat tokenizes TTS text with NLTK punkt_tab and downloads it on first use.
# Baking it in keeps the first call off the network and out of a read-only HOME.
#
# NLTK_DATA is set BEFORE the download, not after: nltk 3.10 refuses to write to
# a download_dir that is not already on nltk.data.path ("Security Violation:
# Unauthorized path"), and nltk.download() reports that by returning False
# rather than raising — so passing download_dir= builds a green image with no
# tokenizer in it. data.find() is the gate that actually fails the build.
ENV NLTK_DATA=/app/nltk_data
RUN mkdir -p /app/nltk_data && \
    python -c "import nltk; nltk.download('punkt_tab')" && \
    python -c "import nltk; print('punkt_tab at', nltk.data.find('tokenizers/punkt_tab'))" && \
    chown -R appuser:appgroup /app/nltk_data

USER appuser

EXPOSE 7860

STOPSIGNAL SIGTERM

# /health is 200 whenever the agent process is up — a dead reservation API is
# reported as degraded, not as an unhealthy container. That is the distinction
# the endpoint exists to make, so the container check follows it.
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

CMD ["uvicorn", "voice_agent.main:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*", \
     "--log-level", "info"]
