@echo off
title SVU / SVNU Admissions RAG
cd /d "%~dp0"

rem If a server is already running, just open the UI and exit.
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if not errorlevel 1 (
    start "" "http://127.0.0.1:8000/"
    exit /b 0
)

if not exist ".venv" (
    python -m venv --system-site-packages .venv
    .venv\Scripts\python -m pip install -r requirements-lite.txt
)

rem Wait until the API is healthy, then open the chat UI in the default browser.
start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000/'; break } } catch {}; Start-Sleep -Milliseconds 500 }"

.venv\Scripts\python -m uvicorn api:app --host 0.0.0.0 --port 8000
if errorlevel 1 pause
