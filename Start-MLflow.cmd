@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run Setup-Sentiment.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m scripts.launch_local --mode mlflow
if errorlevel 1 echo Startup failed. Check logs\mlflow.log for details.
pause
