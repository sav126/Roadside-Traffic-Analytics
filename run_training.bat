@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Project virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo ============================================================================
echo  Roadside Traffic Analytics - Reproducible Training Pipeline
echo ============================================================================
call ".venv\Scripts\activate.bat"
python -u training\train_all.py --skip-existing %*

if errorlevel 1 (
    echo.
    echo [ERROR] Training pipeline exited with an error. Check logs\ for details.
    pause
    exit /b 1
)

echo.
echo [DONE] Training pipeline completed successfully.
pause
endlocal
