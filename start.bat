@echo off
REM One-click start: double-click this file, then open http://localhost:8000
cd /d "%~dp0backend"
if not exist .venv (
  echo First run: installing dependencies, this takes a few minutes...
  python -m venv .venv
  .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python -m pip install -r requirements.txt
)
start "" http://localhost:8000
.venv\Scripts\python -m uvicorn app.server:app --port 8000
