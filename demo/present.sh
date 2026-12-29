#!/bin/sh
# Build the deck if needed, then serve it with the live backend on http://127.0.0.1:8780
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
if [ ! -d "$HERE/web/dist" ]; then
  (cd "$HERE/web" && npm install --no-audit --no-fund && npm run build)
fi
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY=python3
# Load the API key (GEMINI_API_KEY) for the live-LLM dashboard, if a .env is present.
[ -f "$ROOT/.env" ] && { set -a; . "$ROOT/.env"; set +a; }
exec "$PY" "$HERE/server.py" "$@"
