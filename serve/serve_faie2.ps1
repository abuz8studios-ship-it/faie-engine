# Start the FAIE2 server (Qwen3.8-27B) on one GPU only (the other is never visible to it). Logs: serve\logs\faie2_server.*.log
# Usage: .\serve_faie2.ps1 [-Port 8300] [-Ctx 65536] [-Snapshots 4] [-Gpu 1] [-ParkGb 12]
# GPU1 is the dense brain's card; Flash-Next holds GPU0 for its faster link. Two brains on one card thrash.
param([int] $Port = 8300, [int] $Ctx = 65536, [int] $Snapshots = 4, [int] $Gpu = 1, [string] $Alias = 'qwen3.8-27b-faie2', [double] $ParkGb = 12,
      [ValidateSet(1,2,4,8)] [int] $Lanes = 1, [ValidateRange(0,100)] [double] $BatchWaitMs = 20)
# A watchdog restart reuses the last successfully started profile.
$savedLaneProfile = $null
$laneProfilePath = Join-Path $PSScriptRoot 'logs\faie2_profile.json'
if (-not $PSBoundParameters.ContainsKey('Lanes') -and (Test-Path -LiteralPath $laneProfilePath)) {
    $savedLaneProfile = Get-Content -LiteralPath $laneProfilePath -Raw | ConvertFrom-Json
    if ($savedLaneProfile.lanes -notin @(1,2,4,8)) { throw 'Invalid saved lane profile' }
    $Lanes = [int] $savedLaneProfile.lanes
    if (-not $PSBoundParameters.ContainsKey('Ctx')) { $Ctx = [int] $savedLaneProfile.ctx }
    if (-not $PSBoundParameters.ContainsKey('BatchWaitMs')) { $BatchWaitMs = [double] $savedLaneProfile.batch_wait_ms }
}
if ($Ctx -lt 16 -or $BatchWaitMs -lt 0 -or $BatchWaitMs -gt 100) { throw 'Invalid serving profile' }
if ($Lanes -gt 1) {
    if (-not $PSBoundParameters.ContainsKey('Ctx') -and -not $savedLaneProfile) { $Ctx = 2048 }
    if ($Ctx -gt 4096) { throw 'Lane mode supports at most 4096 context tokens per lane' }
}
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $logs 'faie2_server.pid'
if (Test-Path $pidFile) {
    # Only our server: other agents run python.exe too, and Windows reuses PIDs.
    $old = Get-CimInstance Win32_Process -Filter "ProcessId = $([int](Get-Content $pidFile))" -ErrorAction SilentlyContinue
    if ($old -and $old.Name -like 'python*' -and $old.CommandLine -like '*faie2_server.py*') { Stop-Process -Id $old.ProcessId -Force; Start-Sleep 3 }
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "port $Port busy" }
& (Join-Path $PSScriptRoot 'gpu_guard.ps1') -Who faie2
if ($LASTEXITCODE -ne 0) { throw 'GPU guard refused the 27B boot; release the other brain first' }
$uuid = (nvidia-smi --query-gpu=index,uuid --format=csv,noheader | Where-Object { $_ -match "^$Gpu," }).Split(',')[1].Trim()
$env:CUDA_VISIBLE_DEVICES = $uuid
$py = 'C:\Program Files\Python311\python.exe'
$p = Start-Process -FilePath $py -ArgumentList @((Join-Path $PSScriptRoot 'faie2_server.py'), '--port', "$Port", '--ctx', "$Ctx", '--snapshots', "$Snapshots", '--alias', $Alias, '--park-gb', "$ParkGb", '--lanes', "$Lanes", '--batch-wait-ms', "$BatchWaitMs") `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'faie2_server.out.log') -RedirectStandardError (Join-Path $logs 'faie2_server.err.log')
$p.Id | Set-Content $pidFile
$ready = $false
$deadline = (Get-Date).AddSeconds(240)
while ((Get-Date) -lt $deadline) {
    # curl.exe: Invoke-RestMethod (PS 5.1) can hang on the kept-alive connection (seen with fn_server, 2026-10-27)
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    if ($h -match '"status":\s*"ok"') { $ready = $true; break }
    if ($p.HasExited) { throw "server exited with code $($p.ExitCode); see logs\faie2_server.err.log" }
    Start-Sleep 2
}
if (-not $ready) { throw '27B server did not become healthy within 240 seconds' }
[ordered]@{lanes=$Lanes;ctx=$Ctx;batch_wait_ms=$BatchWaitMs} | ConvertTo-Json | Set-Content -LiteralPath $laneProfilePath
$s = (Get-Counter '\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples |
     Where-Object { $_.InstanceName -match "pid_$($p.Id)" } | Measure-Object CookedValue -Sum
"READY pid=$($p.Id) port=$Port shared_mb=$([math]::Round($s.Sum / 1MB, 1))"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
