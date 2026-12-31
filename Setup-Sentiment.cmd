@echo off
setlocal
cd /d "%~dp0"
echo Sentiment Intelligence - dependency setup
if not exist ".venv\Scripts\python.exe" (
    python -m venv --system-site-packages .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m sentiment.verify_artifacts --require-all
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m scripts.import_benchmark_mlflow
if errorlevel 1 goto failed
echo.
echo Setup and imported model verification complete.
pause
exit /b 0
:failed
echo.
echo Setup stopped. Review the error above. Trained model files have not been changed.
pause
exit /b 1
