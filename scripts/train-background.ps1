param([string]$Dataset = "data/Tweets.csv", [switch]$NoMLflow, [string[]]$Models = @("tfidf", "lstm"), [ValidateSet("auto","cpu","cuda")][string]$Device = "cpu", [int]$Threads = 2)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (!(Test-Path -LiteralPath $Dataset)) { throw "Dataset missing: $Dataset" }
$datasetPath = (Resolve-Path -LiteralPath $Dataset).Path
$python = (Get-Command python -ErrorAction Stop).Source
if (Test-Path ".venv/Scripts/python.exe") { $python = (Resolve-Path ".venv/Scripts/python.exe").Path }
New-Item -ItemType Directory -Force logs | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$arguments = @("-u", "-m", "sentiment.train", "--data", ('"' + $datasetPath + '"'), "--device", $Device, "--threads", $Threads, "--tune", "--models") + $Models
if ($NoMLflow) { $arguments += "--no-mlflow" }
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory (Get-Location).Path `
    -RedirectStandardOutput "logs/train-$stamp.log" -RedirectStandardError "logs/train-$stamp.err.log" `
    -WindowStyle Hidden -PassThru
Write-Host "Training PID: $($process.Id); logs/train-$stamp.log and logs/train-$stamp.err.log"
