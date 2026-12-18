@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Kurulum icin README.md dosyasindaki adimlari izleyin.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 main.py
pause
