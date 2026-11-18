# DeepSeek V4.1 Flash on FAIE's own DeepSeek engine (engine\core\build-faie\faie-ds4.exe), 127.0.0.1:8315, both cards,
# vision tower in the engine, behind the front door (:8310, backend "deepseek").
# Launched with our Python 3.11 and engine\core\serve\server.py (in our repo); nothing from reference\project-maya runs.
#   .\serve_ds4.ps1 [-Port 8315] [-BootSec 1800]
#   .\serve_ds4.ps1 -Stop
# Config: serve\ds4_core.json. Logs: serve\logs\ds4_server.*.log, engine log serve\logs\ds4_engine.log.
param([int] $Port = 8315, [int] $BootSec = 1800, [switch] $Stop)
$ErrorActionPreference = 'Stop'
$logs = Join-Path $PSScriptRoot 'logs'
$pidFile = Join-Path $logs 'ds4_server.pid'
$flag = Join-Path $logs 'brain_ds4.expect_up'
$py = 'C:\Program Files\Python311\python.exe'
$core = 'E:\ABU\FAIE2\engine\core'
$cfg = Join-Path $PSScriptRoot 'ds4_core.json'

function Stop-Own {
    if (-not (Test-Path $pidFile)) { return }
    $old = [int] (Get-Content $pidFile)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $old" -ErrorAction SilentlyContinue
    if ($p -and $p.CommandLine -like '*serve\server.py*' -and $p.CommandLine -like '*ds4_core.json*') {
        taskkill.exe /PID $old /T /F | Out-Null   # the whole tree: server.py and its faie-ds4.exe engine
        Start-Sleep 5
        "stopped FAIE DeepSeek tree pid=$old"
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

if ($Stop) { Remove-Item $flag -ErrorAction SilentlyContinue; Stop-Own; return }

Stop-Own
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) { throw "port $Port is in use by pid $($listener.OwningProcess)" }
& (Join-Path $PSScriptRoot 'gpu_guard.ps1') -Who 'ds4' | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'GPU guard refused the boot: a foreign process holds VRAM (serve\logs\gpu_guard.log)' }

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($n in @('ds4_server.out.log', 'ds4_server.err.log')) {
    $f = Join-Path $logs $n
    if ((Test-Path $f) -and ((Get-Item $f).Length -gt 0)) { Move-Item $f (Join-Path $logs ($n -replace '\.log$', ".$stamp.log")) }
}
$p = Start-Process -FilePath $py -ArgumentList @("$core\serve\server.py", '--engine', 'maya', '--config', $cfg, '--port', "$Port") `
    -WorkingDirectory $core -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'ds4_server.out.log') -RedirectStandardError (Join-Path $logs 'ds4_server.err.log')
$p.Id | Set-Content $pidFile
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $BootSec) {
    Start-Sleep 5
    if ((curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null) -match '"status"\s*:\s*"ok"') {
        'up' | Set-Content $flag
        "FAIE DeepSeek up on :$Port pid=$($p.Id) in $([int] ((Get-Date) - $t0).TotalSeconds) s"
        return
    }
    if ($p.HasExited) {
        Get-Content (Join-Path $logs 'ds4_server.err.log') -Tail 30
        throw "FAIE DeepSeek server exited with code $($p.ExitCode) during boot; see serve\logs\ds4_server.err.log"
    }
}
throw "FAIE DeepSeek did not answer /health within $BootSec s"
