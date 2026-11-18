# One isolated GLM test instance. Never writes serve\glm_core.json and never edits routing.
#
#   .\bench\glm_try.ps1 -Name serial_cc1
#   .\bench\glm_try.ps1 -Name par4 -Parallel 4 -SeqCtx 65536 -EnvPairs 'MAYA_GLM_COLD_CACHE=0'
#   .\bench\glm_try.ps1 -Restore         stop the test instance, serve the untouched live config on :8312
#
# The cards hold one GLM, so the live server is stopped, after a traffic check, and its state recorded. The test instance
# takes a copy of glm_core.json, its own port (8313) and its own engine log, so agents on :8310 cannot reach it and no
# bench request can reach them. serve_glm.ps1 -Stop clears glm.expect_up, so the watchdog stays out of the window.
# Rollback at any time, by hand:  .\serve\serve_glm.ps1 -Port 8312
param([string] $Name = '', [int] $Parallel = 1, [int] $SeqCtx = 0, [string[]] $EnvPairs = @(), [switch] $Restore,
      [switch] $StopLive, [int] $TestPort = 8313)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$serve = Join-Path $root 'serve'
$live = Join-Path $serve 'glm_core.json'
$runs = Join-Path $root 'bench\runs'
$py = Join-Path $root 'reference\project-maya\.venv\Scripts\python.exe'
$pidFile = Join-Path $runs 'test_instance.pid'

function Get-PortOwner([int] $port) {
    $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { $c.OwningProcess }
}
function Stop-TestInstance {
    if (Test-Path $pidFile) {
        $old = [int] (Get-Content $pidFile)
        if (Get-Process -Id $old -ErrorAction SilentlyContinue) { taskkill.exe /PID $old /T /F | Out-Null; Start-Sleep 8 }
        Remove-Item $pidFile
    }
}
function Assert-Idle([int] $port) {
    # Two looks 5 s apart: no connection to the port, nothing writing or waiting in the engine. A status without these
    # fields stops here: an unreadable engine is not an idle one.
    $seen = $null
    foreach ($i in 1, 2) {
        $n = @(Get-NetTCPConnection -LocalPort $port -State Established -ErrorAction SilentlyContinue).Count
        $s = curl.exe -s -m 5 "http://127.0.0.1:$port/v1/status" | ConvertFrom-Json
        $a = $s.activity
        if ($null -eq $a -or $null -eq $a.queue -or $null -eq $a.queue.waiting -or $null -eq $a.in_flight -or $null -eq $a.requests) {
            throw "cannot read activity from :$port/v1/status: not stopping it"
        }
        if ($n -gt 0 -or [int] $a.in_flight -gt 0 -or [int] $a.queue.waiting -gt 0) {
            throw "traffic on :$port (connections $n, in flight $($a.in_flight), waiting $($a.queue.waiting)): not stopping it"
        }
        if ($null -ne $seen -and [int] $a.requests -ne $seen) { throw "a request reached :$port during the check: not stopping it" }
        $seen = [int] $a.requests
        if ($i -eq 1) { Start-Sleep 5 }
    }
}

if ($Restore) {
    Stop-TestInstance
    if (Get-PortOwner 8312) { "live already on 8312"; return }
    & (Join-Path $serve 'serve_glm.ps1') -Port 8312
    "live config sha256: $((Get-FileHash $live -Algorithm SHA256).Hash.Substring(0, 16))"
    return
}
if (-not $Name -and -not $StopLive) { throw '-Name is required' }

$pre = @(Get-Process -Name python -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $PID } |
    ForEach-Object { (Get-CimInstance Win32_Process -Filter "ProcessId = $($_.Id)").CommandLine } | Where-Object { $_ -match 'bench[\\/]concurrency\.py' })
if ($pre) { throw 'a benchmark is running: not restarting anything' }

if (Get-PortOwner 8312) {
    Assert-Idle 8312
    $state = [ordered] @{
        when = Get-Date -Format o
        pid = (Get-Content (Join-Path $serve 'logs\glm_server.pid')).Trim()
        engine_pid = (Get-Process maya -ErrorAction SilentlyContinue | Select-Object -First 1).Id
        config_sha256 = (Get-FileHash $live -Algorithm SHA256).Hash
        routes_sha256 = (Get-FileHash (Join-Path $serve 'fn_backends.brains.json') -Algorithm SHA256).Hash
        glm_engine = (Get-Content (Join-Path $serve 'logs\glm_engine') -Raw).Trim()
        rollback = '.\serve\serve_glm.ps1 -Port 8312'
    }
    $state | ConvertTo-Json | Set-Content (Join-Path $runs "live_state_$(Get-Date -Format yyyyMMdd_HHmmss).json")
    & (Join-Path $serve 'serve_glm.ps1') -Stop
    Start-Sleep 6
}
Stop-TestInstance
if ($StopLive) { "cards free"; return }
if (Get-PortOwner $TestPort) { throw "port $TestPort is in use" }

$j = Get-Content $live -Raw | ConvertFrom-Json
if ($Parallel -gt 1) { $j.args = @($j.args) + @('--parallel', "$Parallel") }
$envNew = [ordered] @{}
$j.env.PSObject.Properties | ForEach-Object { $envNew[$_.Name] = $_.Value }
if ($SeqCtx -gt 0) { $envNew['MAYA_GLM_SEQ_CTX'] = "$SeqCtx" }
foreach ($p in $EnvPairs) { $k, $v = $p -split '=', 2; $envNew[$k] = $v }
$j.env = [pscustomobject] $envNew
$j.log = Join-Path $runs "engine_$Name.log"
$cfg = Join-Path $runs "config_$Name.json"
[IO.File]::WriteAllText($cfg, ($j | ConvertTo-Json -Depth 8))

$t0 = Get-Date
$p = Start-Process -FilePath $py -ArgumentList (Join-Path $root 'engine\core\maya.py'), '--config', $cfg, '--port', "$TestPort" `
    -WorkingDirectory (Join-Path $root 'engine\core') -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $runs "server_$Name.out.log") -RedirectStandardError (Join-Path $runs "server_$Name.err.log")
$p.Id | Set-Content $pidFile
$deadline = (Get-Date).AddSeconds(600)
while ($true) {
    Start-Sleep 5
    if ((curl.exe -s -m 3 "http://127.0.0.1:$TestPort/health" 2>$null) -match '"status"\s*:\s*"ok"') { break }
    if ($p.HasExited) { throw "test instance died at boot: see server_$Name.err.log" }
    if ((Get-Date) -gt $deadline) { throw 'test instance did not answer /health in 600 s' }
}
"instance $Name up on :$TestPort in $([int]((Get-Date) - $t0).TotalSeconds) s, config $cfg"
