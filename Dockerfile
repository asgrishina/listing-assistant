FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# The packages change rarely, so they get their own layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --extra cpu --no-install-project --no-cache

COPY src src
RUN uv sync --frozen --no-default-groups --extra cpu --no-editable --no-cache
COPY models models

RUN useradd --no-create-home app && mkdir logs && chown app logs
USER app
EXPOSE 8000
HEALTHCHECK --start-period=30s CMD [".venv/bin/python", "-c", \
    "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD [".venv/bin/uvicorn", "listing_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
