@echo off
cd /d C:\CHITTI
curl -s http://127.0.0.1:11434/api/version >nul 2>&1
if %errorlevel% neq 0 (
    start "" /B ollama serve >nul 2>&1
    timeout /t 4 /nobreak >nul
)
start "" "C:\CHITTI\.venv\Scripts\pythonw.exe" "C:\CHITTI\src\voice_assistant.py"
