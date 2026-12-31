param([int]$ApiPort = 8000, [int]$DashboardPort = 8501, [int]$MLflowPort = 5000, [switch]$NoMLflow)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$root = (Get-Location).Path
$python = (Get-Command python -ErrorAction Stop).Source
if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { $python = (Resolve-Path '.venv/Scripts/python.exe').Path }
$ports = @($ApiPort, $DashboardPort)
if (!$NoMLflow) { $ports += $MLflowPort }
if (($ports | Select-Object -Unique).Count -ne $ports.Count) { throw 'Service ports must be different.' }
foreach ($port in $ports) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
    try { $listener.Start() } catch { throw "Port $port is already in use." } finally { $listener.Stop() }
}
New-Item -ItemType Directory -Force logs | Out-Null
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:API_URL = "http://127.0.0.1:$ApiPort"
$api = Start-Process -FilePath $python -ArgumentList @('-m','uvicorn','sentiment.api:app','--host','127.0.0.1','--port',"$ApiPort") -WorkingDirectory $root -RedirectStandardOutput "$root/logs/api.log" -RedirectStandardError "$root/logs/api.err.log" -WindowStyle Hidden -PassThru
$dashboard = Start-Process -FilePath $python -ArgumentList @('-m','streamlit','run','dashboard.py','--server.address','127.0.0.1','--server.port',"$DashboardPort",'--server.headless','true','--browser.gatherUsageStats','false') -WorkingDirectory $root -RedirectStandardOutput "$root/logs/dashboard.log" -RedirectStandardError "$root/logs/dashboard.err.log" -WindowStyle Hidden -PassThru
$pids = @{api=$api.Id;dashboard=$dashboard.Id}
if (!$NoMLflow) {
    $mlflow = Start-Process -FilePath $python -ArgumentList @('-m','mlflow','ui','--backend-store-uri','sqlite:///mlflow.db','--host','127.0.0.1','--port',"$MLflowPort",'--workers','1') -WorkingDirectory $root -RedirectStandardOutput "$root/logs/mlflow.log" -RedirectStandardError "$root/logs/mlflow.err.log" -WindowStyle Hidden -PassThru
    $pids['mlflow'] = $mlflow.Id
    Write-Host "MLflow: http://127.0.0.1:$MLflowPort (PID $($mlflow.Id))"
}
$pids | ConvertTo-Json | Set-Content logs/service-pids.json
Write-Host "API: http://127.0.0.1:$ApiPort/docs (PID $($api.Id))"
Write-Host "Dashboard: http://127.0.0.1:$DashboardPort (PID $($dashboard.Id))"
Write-Host 'Startup logs are in logs/. Only loopback connections are accepted.'
