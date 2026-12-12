#!/usr/bin/env bash
# Reproduce every result from the raw trip folders.
#
#   scripts/run_all.sh            # run all stages, reuse nothing but the raw data
#   KEEP=1 scripts/run_all.sh     # keep existing results/ (resume)
#
# Needs the raw data at paths.data_root in configs/default.yaml or in
# WAYPOINT_DATA_ROOT. Takes a few hours on a 12-core laptop, most of it in
# the model comparison and the Optuna study.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  else PY=python; fi
fi
PORT=${WAYPOINT_API_PORT:-8000}

if [ "${KEEP:-0}" != 1 ]; then
  echo "== clean state: removing results/ and artifacts/"
  rm -rf results artifacts
fi
mkdir -p results/logs
"$PY" -c "import subprocess,sys,datetime; print('git', subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(), datetime.datetime.now(datetime.UTC).isoformat())" | tee results/logs/run_all_start.txt

for stage in eda candidates features ablation compare tune decode; do
  echo "== stage $stage"
  "$PY" -m waypoint "$stage"
done

echo "== API: start server, call it over the LAN interface, stop it"
"$PY" -m waypoint.api > results/logs/api_server_stdout.txt 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  if "$PY" -c "import httpx,sys; sys.exit(httpx.get('http://127.0.0.1:$PORT/health').status_code!=200)" 2>/dev/null; then break; fi
  sleep 1
done
"$PY" scripts/check_api.py
kill $SERVER; trap - EXIT
cp results/api_runs/server.log results/api_runs/server_log_run_all.jsonl 2>/dev/null || true

echo "== tables and docs"
"$PY" scripts/error_analysis.py
"$PY" scripts/readme_map.py
"$PY" scripts/make_tables.py
"$PY" scripts/update_docs.py

echo "== lint and tests"
"$PY" -m ruff check .
"$PY" -m ruff format --check .
"$PY" -m pytest
echo "== done"
