#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[ERROR] Virtual environment not found at .venv/bin/python"
  exit 1
fi
if [ ! -d "frontend/node_modules" ]; then
  echo "[ERROR] Frontend dependencies not installed. Run npm install in frontend/ first."
  exit 1
fi

echo "Starting FastAPI backend on http://${BACKEND_HOST}:${BACKEND_PORT}..."
.venv/bin/python -m uvicorn backend.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" &
BACK_PID=$!
trap "kill $BACK_PID 2>/dev/null || true" EXIT

echo "Starting React frontend on http://localhost:5173..."
cd frontend && npm run dev
