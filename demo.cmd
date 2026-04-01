@echo off
echo =========================================
echo   LLM Support Agent — Demo Runner
echo =========================================
echo.

where python >nul 2>nul
if %errorlevel% neq 0 ( echo ERROR: Python not found. && exit /b 1 )

if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
) else (
    echo [1/3] Virtual environment exists.
)

call .venv\Scripts\activate.bat

echo.
echo [2/3] Installing dependencies...
pip install -r requirements.txt -q

if not exist ".env" (
    copy .env.example .env
    echo   Created .env from template.
)

echo.
echo =========================================
echo   LLM Support Agent
echo =========================================
echo.
echo   No OPENAI_API_KEY? Runs in DEMO MODE.
echo   Set OPENAI_API_KEY in .env for real LLM.
echo.
echo   Swagger UI: http://localhost:8000/docs
echo.
echo =========================================
echo.
echo [3/3] Starting server at http://localhost:8000 ...
echo.
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
