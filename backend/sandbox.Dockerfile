# Docker is already the repository's execution boundary. Only this separate service
# receives its CLI and socket; neither is added to the web/API image.
FROM docker:29.10.1-cli AS docker_client
FROM python:3.11.18-slim-bookworm AS dependencies
WORKDIR /build
COPY backend/requirements.txt ./requirements.txt
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.11.18-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app:/app/backend
RUN groupadd --system --gid 10001 medha \
    && useradd --system --uid 10001 --gid medha --home-dir /app medha \
    && mkdir -p /app /data/agent-workspaces && chown -R medha:medha /data
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=docker_client /usr/local/bin/docker /usr/local/bin/docker
WORKDIR /app
COPY backend ./backend
COPY websearch ./websearch
COPY safety ./safety
COPY medha_local_llm ./medha_local_llm
USER 10001:10001
CMD ["python", "-m", "app.sandbox.worker"]
