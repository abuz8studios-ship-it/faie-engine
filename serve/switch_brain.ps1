# One command to choose what the two GPUs run. Rollback is the same command with the other name.
#   switch_brain.ps1 -To flashnext   Flash-Next on both GPUs; 27B unloaded
#   switch_brain.ps1 -To 27b         27B on GPU1, Flash-Next one-card on GPU0 (the 11-03 layout)
#   switch_brain.ps1 -To glm         GLM on both GPUs from engine\core, 32K context
param([Parameter(Mandatory)] [ValidateSet('flashnext', '27b', 'glm')] [string] $To, [int] $Ctx = 262144)
$ErrorActionPreference = 'Stop'
$serve = $PSScriptRoot
$logs = Join-Path $serve 'logs'
$py = 'E:\ABU\venvs\sb1\Scripts\python.exe'
function Write-SwitchLog($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; Add-Content (Join-Path $logs 'switch_brain.log') $l }
function Stop-Port($port, $pattern) {
    $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $c) { return }
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $($c.OwningProcess)"
    if ($p.CommandLine -notlike $pattern) { throw "port $port is not ours: $($p.Name)" }
    Stop-Process -Id $p.ProcessId -Force
    Write-SwitchLog "stopped pid $($p.ProcessId) on :$port"
}
function Wait-Healthy($port, $sec) {
    $t = Get-Date
    while (((Get-Date) - $t).TotalSeconds -lt $sec) {
        if ((curl.exe -s -m 3 "http://127.0.0.1:$port/health" 2>$null) -match '"status":\s*"ok"') { return $true }
        $pf = Join-Path $logs 'sparse_server.pid'
        if ($port -eq 8311 -and (Test-Path $pf) -and -not (Get-Process -Id ([int](Get-Content $pf)) -ErrorAction SilentlyContinue)) { return $false }
        Start-Sleep 3
    }
    return $false
}
function Set-FrontDefault($backend) {
    $f = Join-Path $serve 'fn_backends.brains.json'
    $t = [IO.File]::ReadAllText($f)
    [IO.File]::WriteAllText($f, ($t -replace '"default":\s*"[^"]+"', "`"default`": `"$backend`""))
    & (Join-Path $serve 'serve_fn.ps1') -Port 8310 -Config $f | ForEach-Object { Write-SwitchLog $_ }
    'up' | Set-Content (Join-Path $logs 'watchdog.expect_up')
}

Remove-Item (Join-Path $logs 'brain_faie2.expect_up'), (Join-Path $logs 'brain_sparse.expect_up') -ErrorAction SilentlyContinue
Stop-Port 8311 '*fn_server.py*'
Stop-Port 8300 '*faie2_server.py*'
& (Join-Path $serve 'serve_glm.ps1') -Stop | ForEach-Object { Write-SwitchLog $_ }
Start-Sleep 5
Write-SwitchLog "cards empty: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
if ($To -eq 'glm') {
    'core' | Set-Content (Join-Path $logs 'glm_engine')
    & (Join-Path $serve 'serve_glm.ps1') -Port 8312 | ForEach-Object { Write-SwitchLog $_ }
    Set-FrontDefault 'glm'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'glm-5.3-flash' 131072 | ForEach-Object { Write-SwitchLog $_ }
} elseif ($To -eq 'flashnext') {
    'two' | Set-Content (Join-Path $logs 'sparse_mode')
    & (Join-Path $serve 'serve_sparse.ps1') -Ctx $Ctx | ForEach-Object { Write-SwitchLog $_ }
    if (-not (Wait-Healthy 8311 420)) { throw 'Flash-Next did not become healthy; see serve\logs\sparse_server.err.log' }
    'up' | Set-Content (Join-Path $logs 'brain_sparse.expect_up')
    Set-FrontDefault 'faie2fn'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'qwen3.8-flash-next-faie2fn' $Ctx | ForEach-Object { Write-SwitchLog $_ }
} else {
    'one' | Set-Content (Join-Path $logs 'sparse_mode')
    & (Join-Path $serve 'serve_faie2.ps1') -Gpu 1 | ForEach-Object { Write-SwitchLog $_ }
    'up' | Set-Content (Join-Path $logs 'brain_faie2.expect_up')
    & (Join-Path $serve 'serve_sparse.ps1') -Gpu 0 | ForEach-Object { Write-SwitchLog $_ }
    if (-not (Wait-Healthy 8311 420)) { throw 'Flash-Next did not become healthy' }
    'up' | Set-Content (Join-Path $logs 'brain_sparse.expect_up')
    Set-FrontDefault 'faie2'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'qwen3.8-27b-faie2' 65536 | ForEach-Object { Write-SwitchLog $_ }
}
Write-SwitchLog "cards now: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
