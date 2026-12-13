@echo off
cd /d C:\CHITTI

tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe">NUL
if "%ERRORLEVEL%"=="1" (
    start "" /B ollama serve > C:\CHITTI\ollama.log 2>&1
    timeout /t 3 /nobreak > NUL
)

taskkill /F /IM pythonw.exe > NUL 2>&1

start "" /B C:\CHITTI\.venv\Scripts\pythonw.exe C:\CHITTI\src\ui\hud_overlay.py
start "" /B C:\CHITTI\.venv\Scripts\pythonw.exe C:\CHITTI\src\voice_assistant.py