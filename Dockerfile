# API image. Trip data is mounted, never baked in:
#   docker build -t waypoint-api .
#   docker run --rm -p 8000:8000 -v "/path/to/trips:/data/trips:ro" waypoint-api
# /data/trips must hold one folder per trip (<id>/<id>.track, .nodes, .arcs[, .route]).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY artifacts ./artifacts
COPY ui ./ui
RUN pip install --no-cache-dir --no-deps -e .

ENV WAYPOINT_DATA_ROOT=/data \
    WAYPOINT_SERVE_DIR=/data/trips \
    WAYPOINT_API_HOST=0.0.0.0 \
    WAYPOINT_API_PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import httpx,sys; sys.exit(httpx.get('http://127.0.0.1:8000/health').status_code != 200)"
CMD ["python", "-m", "waypoint.api"]
