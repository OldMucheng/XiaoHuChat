@echo off
setlocal

cd /d "%~dp0"

echo.
echo ========================================
echo      XiaoHuChat launcher
echo ========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.10+ and add it to PATH.
    pause
    exit /b 1
)

if not exist "requirements.txt" (
    echo [ERROR] requirements.txt was not found. Run this file from the project root.
    pause
    exit /b 1
)

if not exist "XiaoHu_local_env\.env" (
    echo [INFO] XiaoHu_local_env\.env was not found. Creating it from .env.example.
    if not exist "XiaoHu_local_env" mkdir "XiaoHu_local_env"
    if exist ".env.example" copy ".env.example" "XiaoHu_local_env\.env" >nul
)

echo [1/3] Installing/checking dependencies...
python -m pip install -r requirements.txt -q
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo [2/3] Starting XiaoHuChat...
python start.py
if errorlevel 1 (
    echo [ERROR] Startup failed. Check the message above.
    pause
    exit /b 1
)

echo [3/3] Launcher finished.
pause
