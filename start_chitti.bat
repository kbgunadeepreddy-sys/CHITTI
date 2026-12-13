@echo off
rem Runs from wherever the repo was cloned (%~dp0 = this file's folder).
cd /d "%~dp0"
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1 || start "" /B ollama serve
timeout /t 2 /nobreak >nul
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0src\ui\hud_overlay.py"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0src\voice_assistant.py" >> "%~dp0chitti.log" 2>&1
