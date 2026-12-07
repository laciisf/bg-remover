#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

PYTHON_CMD=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD="python"
else
    echo "[ERROR] Python 3.10+ is required."
    exit 1
fi

if [ ! -f ".venv/bin/python" ]; then
    echo "[Setup] Creating virtual environment..."
    "$PYTHON_CMD" -m venv .venv
    echo "[Setup] Installing dependencies..."
    .venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
    .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python app.py "$@"
