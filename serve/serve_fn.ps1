# Start (or stop) the FAIE2-FN server on 127.0.0.1. It uses both GPUs. Logs: serve\logs\fn_server.*.log
# Usage: .\serve_fn.ps1 [-Port 8310] [-Ctx 16384] [-Snapshots 4] [-Config fn_backends.json] [-Python path] [-OneCard 0]
#        .\serve_fn.ps1 -Stop
# -OneCard N: run on GPU N alone (the other GPU is never opened); routed experts that do not fit are read from RAM.
# Only the process this script started (PID in logs\fn_server.pid, a python running fn_server.py) is ever stopped.
param([int] $Port = 8310, [int] $Ctx = 16384, [int] $Snapshots = 4, [string] $Config = '', [string] $Python = '',
      [string] $OneCard = '', [switch] $Stop)
$ErrorActionPreference = 'Stop'
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $logs 'fn_server.pid'

function Stop-Own {
    if (-not (Test-Path $pidFile)) { return }
    $old = [int] (Get-Content $pidFile)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $old" -ErrorAction SilentlyContinue
    if ($p -and $p.Name -like 'python*' -and $p.CommandLine -like '*fn_server.py*') {
        Stop-Process -Id $old -Force
        Start-Sleep 3
        "stopped pid=$old"
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

if ($Stop) { Stop-Own; return }
Stop-Own
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "port $Port is in use by another program" }
if (-not $Python) {
    $Python = if ($env:FN_PYTHON) { $env:FN_PYTHON }
              elseif (Test-Path 'C:\Program Files\Python311\python.exe') { 'C:\Program Files\Python311\python.exe' }
              else { (Get-Command python -ErrorAction Stop).Source }
}
$args_ = @((Join-Path $PSScriptRoot 'fn_server.py'), '--port', "$Port", '--ctx', "$Ctx", '--snapshots', "$Snapshots")
if ($Config) { $args_ += @('--config', (Resolve-Path $Config).Path) }
if ($OneCard -ne '') { $env:FN_ONE_CARD = $OneCard } else { Remove-Item Env:FN_ONE_CARD -ErrorAction SilentlyContinue }
# Rotate, never truncate: a revive must preserve the dead server's last words
# (2026-10-31: an unordered 01:19 death left no cause -- logs were overwritten).
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($n in @('fn_server.out.log', 'fn_server.err.log')) {
    $f = Join-Path $logs $n
    if ((Test-Path $f) -and ((Get-Item $f).Length -gt 0)) {
        Move-Item $f (Join-Path $logs ($n -replace '\.log$', ".$stamp.log")) -Force
    }
}
Get-ChildItem (Join-Path $logs 'fn_server.*.log') -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -Skip 10 | Remove-Item -Force
$p = Start-Process -FilePath $Python -ArgumentList $args_ -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'fn_server.out.log') -RedirectStandardError (Join-Path $logs 'fn_server.err.log')
$p.Id | Set-Content $pidFile
$deadline = (Get-Date).AddSeconds(600)
while ((Get-Date) -lt $deadline) {
    # curl.exe, not Invoke-RestMethod: in Windows PowerShell 5.1 it hung on the kept-alive connection after the first
    # good reply (2026-10-27), and its -TimeoutSec did not fire
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    if ($h -match '"status":\s*"ok"') { break }
    if ($p.HasExited) {
        Get-Content (Join-Path $logs 'fn_server.out.log') -Tail 20
        throw "server exited with code $($p.ExitCode); see serve\logs\fn_server.err.log"
    }
    Start-Sleep 2
}
"READY pid=$($p.Id) http://127.0.0.1:$Port/v1"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
