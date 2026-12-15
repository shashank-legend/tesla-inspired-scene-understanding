#!/usr/bin/env bash
# One-command start for macOS / Linux:  ./start.sh   then open http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")/backend"
if [ ! -d .venv ]; then
  echo "First run: installing dependencies, this takes a few minutes..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  # CPU build of PyTorch on Linux; the default macOS wheel already supports CPU/MPS
  if [ "$(uname)" = "Linux" ]; then
    .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  else
    .venv/bin/python -m pip install torch torchvision
  fi
  .venv/bin/python -m pip install -r requirements.txt
fi
(sleep 2 && (open http://localhost:8000 2>/dev/null || xdg-open http://localhost:8000 2>/dev/null || true)) &
exec .venv/bin/python -m uvicorn app.server:app --port 8000
