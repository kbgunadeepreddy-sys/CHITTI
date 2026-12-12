@echo off
cd /d C:\CHITTI
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1 || start "" /B ollama serve
timeout /t 2 /nobreak >nul
start "" "C:\CHITTI\.venv\Scripts\pythonw.exe" "C:\CHITTI\src\ui\hud_overlay.py"
start "" "C:\CHITTI\.venv\Scripts\pythonw.exe" "C:\CHITTI\src\voice_assistant.py" >> "C:\CHITTI\chitti.log" 2>&1