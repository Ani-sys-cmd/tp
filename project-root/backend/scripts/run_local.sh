#!/usr/bin/env bash
set -e
# Runs backend locally with a venv (dev)
cd "$(dirname "$0")/.."
python -m venv .venv || true
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
