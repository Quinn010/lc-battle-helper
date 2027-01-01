@echo off
cd /d "%~dp0\.."
if not exist ".venv\Scripts\uvicorn.exe" (
    echo Virtualenv not found. Running install_local.ps1 first...
    powershell -ExecutionPolicy Bypass -File scripts\install_local.ps1
    exit /b %ERRORLEVEL%
)
echo Starting LC Battle Helper on http://127.0.0.1:8765 ...
".venv\Scripts\uvicorn.exe" server.app:app --host 127.0.0.1 --port 8765
