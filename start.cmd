@echo off
rem Starts the optional Python sidecar (librosa/earshot) and the visualizer, then opens it in the browser.
cd /d "%~dp0"
start "cymatics-sidecar" /min sidecar\.venv\Scripts\python.exe sidecar\server.py
cd app
start "" http://localhost:5178
npm run dev
