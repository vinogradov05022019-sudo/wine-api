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
"%PY%" client_demo.py
if errorlevel 1 goto failed
pause
exit /b 0

:failed
pause
exit /b 1
