@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

title SnapCut - Fast Background Remover

set "PYTHON_CMD="
where python >nul 2>&1 && set "PYTHON_CMD=python"
if "%PYTHON_CMD%"=="" (
    where py >nul 2>&1 && set "PYTHON_CMD=py -3"
)

if "%PYTHON_CMD%"=="" (
    echo [ERROR] Python 3.10+ is required. Download it from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating virtual environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [Setup] Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" app.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] App exited with an error.
    pause
)
