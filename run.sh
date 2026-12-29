#!/bin/sh
# One command for the interactive talks: installs what is missing, builds the deck, serves it with
# the live backend and opens it in the browser. Needs Python 3 and Node 18+.
#
#   ./run.sh          the course talk on running it in parallel   http://127.0.0.1:8780/pagp
#   ./run.sh atis     the conference talk                         http://127.0.0.1:8780/
set -e
cd "$(dirname "$0")"

case "${1:-pagp}" in
  pagp) URL=http://127.0.0.1:8780/pagp ;;
  atis) URL=http://127.0.0.1:8780/ ;;
  *) echo "usage: ./run.sh [pagp|atis]"; exit 1 ;;
esac
HEALTH=http://127.0.0.1:8780/api/health
open_url() {
  if command -v open >/dev/null 2>&1; then open "$URL"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"
  else echo "Open $URL"; fi
}

if curl -fs "$HEALTH" >/dev/null 2>&1; then
  echo "Already running: opening $URL"
  open_url
  exit 0
fi

command -v python3 >/dev/null 2>&1 || { echo "Needs Python 3: https://www.python.org/downloads/"; exit 1; }
command -v npm >/dev/null 2>&1 || { echo "Needs Node 18 or newer: https://nodejs.org/"; exit 1; }

# Python packages in .venv, once (and again when requirements.txt changes). mpi4py is left out:
# it needs a system MPI, and only the MPI benchmark uses it, not the talks.
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
  echo "Setting up Python packages in .venv (first run takes a few minutes)..."
  [ -x .venv/bin/python ] || python3 -m venv .venv
  grep -v '^mpi4py' requirements.txt > .venv/requirements-talk.txt
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r .venv/requirements-talk.txt
  touch .venv/.ready
fi

# The deck: install once, then rebuild every time, so the page always matches the code.
(
  cd demo/web
  if [ ! -d node_modules ] || [ package-lock.json -nt node_modules ]; then
    echo "Installing the deck's packages..."
    npm ci --no-audit --no-fund
  fi
  npm run build --silent
)

# Open the browser as soon as the server answers.
(
  i=0
  while [ $i -lt 60 ]; do
    if curl -fs "$HEALTH" >/dev/null 2>&1; then open_url; exit 0; fi
    sleep 0.5
    i=$((i + 1))
  done
) &

# The API key (GEMINI_API_KEY) for the live-LLM dashboard, if a .env is present.
[ -f .env ] && { set -a; . ./.env; set +a; }

echo "Serving $URL  (Ctrl+C to stop)"
exec .venv/bin/python demo/server.py
