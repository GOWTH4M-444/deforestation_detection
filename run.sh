#!/usr/bin/env bash
# One command for macOS / Linux:  bash run.sh
# Creates .venv, installs dependencies (first run only), then starts the dashboard.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
"$PY" - <<'PYCHK' || { echo "Python 3.10 or newer is required (set PYTHON=/path/to/python3.12)."; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)
PYCHK

if [ ! -d .venv ]; then
  echo ">> Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.deps-installed ] || [ requirements.txt -nt .venv/.deps-installed ]; then
  echo ">> Installing dependencies (first run takes a few minutes)"
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  touch .venv/.deps-installed
fi

echo ">> Starting dashboard at http://localhost:${PORT:-8501}"
exec streamlit run app.py --server.port "${PORT:-8501}" "$@"
