#!/usr/bin/env bash
# Start the API (laptop 1). Binds 0.0.0.0:8000 unless WAYPOINT_API_HOST/PORT say otherwise.
# Serve a different trip directory with WAYPOINT_SERVE_DIR=/path/to/my_trips.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}
exec "$PY" -m waypoint.api
