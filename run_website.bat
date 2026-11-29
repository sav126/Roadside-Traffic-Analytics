@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

if not defined BACKEND_HOST set "BACKEND_HOST=127.0.0.1"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    echo         Create it with: python -m venv .venv
    echo         Then activate .venv, install PyTorch ^(CUDA or CPU^), and run: pip install -r requirements.txt
    echo         See README.md for full setup instructions.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend dependencies not installed. Run "npm install" inside frontend\ first.
    pause
    exit /b 1
)

echo ============================================================================
echo  TrafficPulse — Roadside Traffic Analytics ^& Congestion Forecasting
echo  Backend API: http://%BACKEND_HOST%:%BACKEND_PORT%
echo  Frontend UI: http://localhost:5173
echo ============================================================================

start "TrafficPulse Backend" cmd /k "cd /d "%PROJECT_ROOT%" && .venv\Scripts\python.exe -m uvicorn backend.main:app --host %BACKEND_HOST% --port %BACKEND_PORT%"
start "TrafficPulse Frontend" cmd /k "cd /d "%PROJECT_ROOT%\frontend" && npm run dev"

echo.
echo Both services started in separate terminals.
echo Open http://localhost:5173 in your browser.
endlocal
