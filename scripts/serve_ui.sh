#!/usr/bin/env bash
# Serve the UI. Open http://localhost:5500/?api=http://<api-host>:8000
set -euo pipefail
cd "$(dirname "$0")/../ui"
exec python3 -m http.server "${1:-5500}"
