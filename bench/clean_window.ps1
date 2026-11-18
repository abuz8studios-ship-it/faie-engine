# The full clean-card window, approved by Ahmad 2026-11-06: wait for GLM to go idle, stop it, quit OPC-1, run the cold-cache
# order test and the context runs, profile a token, map the hardware under load, then bring GLM and OPC-1 back, whatever
# happens. Normal privilege on purpose: tonight's engines run as last night's did. Only bench\hw_watch.ps1 is elevated.
$ErrorActionPreference = 'Stop'
$try = Join-Path $PSScriptRoot 'glm_try.ps1'
$bench = Join-Path $PSScriptRoot 'concurrency.py'
$runs = Join-Path $PSScriptRoot 'runs'
$opcExe = 'C:\ABUZ8-Agents\ABUZ8-OPC-1\OPENCLAW-1.exe'
$script:opcStopped = $false

function Write-Stage([string] $m) { "=== $(Get-Date -Format HH:mm:ss) $m" }

function Wait-LiveIdle([int] $maxSeconds = 3600) {
    $until = (Get-Date).AddSeconds($maxSeconds)
    $calm = 0
    while ((Get-Date) -lt $until) {
        $n = @(Get-NetTCPConnection -LocalPort 8312 -State Established -ErrorAction SilentlyContinue).Count
        $a = (curl.exe -s -m 5 http://127.0.0.1:8312/v1/status | ConvertFrom-Json).activity
        if ($null -ne $a -and [int] $a.in_flight -eq 0 -and [int] $a.queue.waiting -eq 0 -and $n -eq 0) { $calm++ } else { $calm = 0 }
        if ($calm -ge 3) { return }
        Start-Sleep 10
    }
    throw "GLM did not go idle in $maxSeconds s: nothing was stopped"
}

function Stop-OpcOne {
    # taskkill writes to stderr; under the script's Stop preference PowerShell 5 turns that into a terminating error
    # (window3, 11-06 21:01). Keep this function on Continue and judge success by the ports and processes instead.
    $ErrorActionPreference = 'Continue'
    if (-not (Get-Process OPENCLAW-1 -ErrorAction SilentlyContinue)) { 'OPC-1 not running: nothing to quit'; return }
    $mains = @(Get-CimInstance Win32_Process -Filter "Name = 'OPENCLAW-1.exe'" | Where-Object { $_.CommandLine -notmatch '--type=' -and $_.ParentProcessId -notin (Get-Process OPENCLAW-1 -ErrorAction SilentlyContinue).Id })
    foreach ($m in $mains) { taskkill.exe /PID $m.ProcessId /T 2>&1 | Out-Null }
    $script:opcStopped = $true
    foreach ($i in 1..12) { Start-Sleep 5; if (-not (Get-Process OPENCLAW-1 -ErrorAction SilentlyContinue)) { break } }
    foreach ($p in Get-Process OPENCLAW-1 -ErrorAction SilentlyContinue) { taskkill.exe /PID $p.Id /T /F 2>&1 | Out-Null }
    Start-Sleep 5
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'ABUZ8-OPC-1\\resources\\(engine|hands|subscription|voice)' -or $_.CommandLine -match 'ComfyUI.*main\.py' } |
        ForEach-Object { taskkill.exe /PID $_.ProcessId /T /F 2>&1 | Out-Null }
    Start-Sleep 5
    if (Get-NetTCPConnection -LocalPort 8111 -State Listen -ErrorAction SilentlyContinue) { throw 'Ornith is still on :8111' }
}

function Start-HardwareLog([string] $label, [int] $seconds) { "$seconds" | Set-Content (Join-Path $runs "hw_request_$label.txt") }

function Show-Cards { nvidia-smi --query-gpu=index,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader }

try {
    Write-Stage 'waiting for GLM to go idle'
    Wait-LiveIdle
    Write-Stage 'stopping GLM'
    & $try -StopLive
    Write-Stage 'quitting OPC-1'
    Stop-OpcOne
    Show-Cards
    Start-Sleep 20
    Write-Stage 'hardware map: idle cards'
    Start-HardwareLog 'idle' 60
    Start-Sleep 75
    Show-Cards

    Write-Stage 'cold-cache order test, then context lengths'
    & (Join-Path $PSScriptRoot 'cache_and_context.ps1') -NoRestore

    Write-Stage 'token profile (debug timing: its shape counts, not its speed)'
    foreach ($s in 1, 2) {
        $n = "prof_s$s"
        & $try -Name $n -EnvPairs 'MAYA_GLM_PROF=16', 'MAYA_GLM_LANE_PROF=1'
        python $bench --name $n --config (Join-Path $runs "config_$n.json") --phase warm --levels 1 --runs D
        curl.exe -s -m 90 -X POST http://127.0.0.1:8313/models/unload -H 'Content-Type: application/json' -d '{\"model\":\"glm-5.3-flash\"}'
        Start-Sleep 20
    }

    Write-Stage 'hardware map: under load'
    $n = 'map_load'
    & $try -Name $n
    Start-HardwareLog 'load' 150
    python $bench --name $n --config (Join-Path $runs "config_$n.json") --phase warm --levels '1,4' --runs D
    Start-Sleep 30
} finally {
    Write-Stage 'restoring GLM'
    & $try -Restore
    if ($script:opcStopped) {
        Write-Stage 'restarting OPC-1 from the shell, unelevated'
        Start-Process explorer.exe -ArgumentList "`"$opcExe`""
    }
    Show-Cards
    Write-Stage 'window done'
    'WINDOW_DONE' | Set-Content (Join-Path $runs 'window3.done')
}
