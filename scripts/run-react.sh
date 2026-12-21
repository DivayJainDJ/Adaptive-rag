#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
API_PORT=${KNOWLEDGEOPS_API_PORT:-8001}
UI_PORT=${KNOWLEDGEOPS_REACT_PORT:-5173}
PYTHON=${KNOWLEDGEOPS_PYTHON:-venv/bin/python}
if [ ! -x "$PYTHON" ] && [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi
if [ ! -x "$PYTHON" ]; then echo "Create the Python virtual environment and install requirements.txt." >&2; exit 1; fi
if [ ! -x frontend/node_modules/.bin/vite ]; then echo "Run npm ci in frontend first." >&2; exit 1; fi
"$PYTHON" -m uvicorn src.main:app --host 127.0.0.1 --no-access-log --port "$API_PORT" &
api_pid=$!
cleanup() { kill "$api_pid" "${ui_pid:-$api_pid}" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
tries=0
until curl -fsS --max-time 2 "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; do
  kill -0 "$api_pid" 2>/dev/null || exit 1
  tries=$((tries + 1))
  if [ "$tries" -ge 30 ]; then echo "API did not start." >&2; exit 1; fi
  sleep 1
done
kill -0 "$api_pid" 2>/dev/null || exit 1
export KNOWLEDGEOPS_API_URL="http://127.0.0.1:$API_PORT"
frontend/node_modules/.bin/vite frontend --host 127.0.0.1 --port "$UI_PORT" --strictPort --config frontend/vite.config.ts &
ui_pid=$!
wait "$ui_pid"
