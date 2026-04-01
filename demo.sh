#!/usr/bin/env bash
set -euo pipefail

echo "========================================="
echo "  LLM Support Agent — Demo Runner"
echo "========================================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
  echo "ERROR: Python 3 not found."
  exit 1
fi
PYTHON=$(command -v python3 || command -v python)

# Create venv if needed
if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment..."
  $PYTHON -m venv .venv
else
  echo "[1/3] Virtual environment exists."
fi

# Activate
if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
elif [ -f ".venv/Scripts/activate" ]; then
  source .venv/Scripts/activate
fi

# Install deps
echo ""
echo "[2/3] Installing dependencies..."
pip install -r requirements.txt -q

# Setup .env
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "  Created .env from template."
fi

echo ""
echo "========================================="
echo "  LLM Support Agent"
echo "========================================="
echo ""

if [ -z "${OPENAI_API_KEY:-}" ] && ! grep -q "^OPENAI_API_KEY=sk-" .env 2>/dev/null; then
  echo "  No OPENAI_API_KEY found."
  echo "  Running in DEMO MODE (canned responses)."
  echo ""
  echo "  To use real LLM, set OPENAI_API_KEY in .env"
  export DEMO_MODE=true
else
  echo "  OPENAI_API_KEY found. Running with real LLM."
fi

echo ""
echo "  Endpoints:"
echo "    POST /chat    — Ask a question"
echo "    POST /ingest  — Add documents"
echo "    GET  /health  — Health check"
echo "    GET  /docs    — Interactive Swagger UI"
echo ""
echo "========================================="
echo ""
echo "[3/3] Starting server at http://localhost:8000 ..."
echo "      Swagger UI at http://localhost:8000/docs"
echo ""
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
