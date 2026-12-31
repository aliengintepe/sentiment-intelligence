param([switch]$InstallTrainingTools)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$basePython = (Get-Command python -ErrorAction Stop).Source
if (!(Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    # Reuse already installed CPU PyTorch and serving packages without changing global Python.
    & $basePython -m venv --system-site-packages .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
$requirements = if ($InstallTrainingTools) { 'requirements-dev.txt' } else { 'requirements-inference.txt' }
& $python -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check internet access and the available Python wheels.' }
& $python -m sentiment.verify_artifacts --require-all
if ($LASTEXITCODE -ne 0) { throw 'Model verification failed.' }
if ($InstallTrainingTools) {
    & $python -m scripts.import_benchmark_mlflow
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark import into local MLflow failed.' }
}
Write-Host 'Setup complete. Run scripts/start-local.ps1 to serve the trained models.'
