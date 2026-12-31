@echo off
title TrendForge AI Workbench
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo [TrendForge AI] Virtual environment not found. Please run setup first.
    pause
    exit /b 1
)

REM If server is already running on port 8501, open browser immediately
netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [TrendForge AI] Already running on http://localhost:8501
    start "" "http://localhost:8501"
    exit /b 0
)

echo [TrendForge AI] Starting Technical Analytics Workbench...
".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --server.headless false
if %errorlevel% neq 0 (
    echo.
    echo [TrendForge AI] Server exited with an error. Check output above.
    pause
)
