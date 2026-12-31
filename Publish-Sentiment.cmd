@echo off
setlocal
cd /d "%~dp0"
echo Sentiment Intelligence - GitHub publication
where git >nul 2>nul
if errorlevel 1 (
    echo Git is required. Install Git for Windows first.
    goto failed
)
if not exist ".git" (
    git init -b main
    if errorlevel 1 goto failed
)
git remote get-url origin >nul 2>nul
if errorlevel 1 (
    git remote add origin https://github.com/aliengintepe/sentiment-intelligence.git
    if errorlevel 1 goto failed
)
for /f "delims=" %%R in ('git remote get-url origin') do set "REMOTE=%%R"
if not "%REMOTE%"=="https://github.com/aliengintepe/sentiment-intelligence.git" (
    echo Unexpected origin: %REMOTE%
    echo Check your Git remote before publishing.
    goto failed
)
git add -- .dockerignore .gitignore .github/workflows/ci.yml README.md Dockerfile compose.yaml dashboard.py requirements*.txt Setup-Sentiment.cmd Start-MLflow.cmd Start-Sentiment.cmd Publish-Sentiment.cmd sentiment scripts tests docs notebooks data/README.md artifacts/.gitkeep
if errorlevel 1 goto failed
git diff --cached --check
if errorlevel 1 goto failed
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "Release Sentiment Intelligence"
    if errorlevel 1 goto failed
)
for /f "delims=" %%B in ('git branch --show-current') do set "BRANCH=%%B"
if not "%BRANCH%"=="main" (
    echo Current branch is not main. Review it before publishing.
    goto failed
)
git push -u origin main
if errorlevel 1 goto failed
echo.
echo Published successfully.
echo https://github.com/aliengintepe/sentiment-intelligence
pause
exit /b 0
:failed
echo.
echo Publication stopped. Review the message above.
echo Your local source and trained models were not deleted.
pause
exit /b 1
