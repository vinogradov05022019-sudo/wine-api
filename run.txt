@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Create venv and install requirements.txt first. See README.md.
    goto failed
)
if not exist "wine.db" (
    "%PY%" init_db.py
    if errorlevel 1 goto failed
)
"%PY%" app.py
if errorlevel 1 goto failed
pause
exit /b 0

:failed
pause
exit /b 1
