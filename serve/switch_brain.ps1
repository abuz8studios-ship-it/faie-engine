# One command to choose what the two GPUs run. Rollback is the same command with the other name.
#   switch_brain.ps1 -To flashnext   Flash-Next on both GPUs; 27B unloaded
#   switch_brain.ps1 -To 27b         27B on GPU1, Flash-Next one-card on GPU0 (the 11-03 layout)
#   switch_brain.ps1 -To glm         GLM on both GPUs from engine\core, 262144 context
#   switch_brain.ps1 -To deepseek    DeepSeek V4.1 Flash on FAIE core faie-ds4.exe (:8315), both GPUs
#   switch_brain.ps1 -To gguf -Model <shard 1 .gguf>   any GGUF on llama-server b11960 (:8314), both GPUs
# DeepSeek selects the FAIE core and repoints local agents. Generic GGUF keeps its existing adapter behavior.
# Every boot first passes serve\gpu_guard.ps1: no brain starts while a foreign process holds VRAM.
param([Parameter(Mandatory)] [ValidateSet('flashnext', '27b', 'glm', 'deepseek', 'gguf')] [string] $To, [int] $Ctx = 262144,
      [string] $Model = '', [int] $GgufCtx = 32768, [ValidateSet(1,2,4,8)] [int] $Lanes = 1)
if ($Lanes -gt 1 -and $To -ne '27b') { throw '-Lanes > 1 is supported only for -To 27b' }
$DEEPSEEK = 'E:\ABU\MODELS\llm\deepseek-v4.1-flash-1017-gsq\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf'
if ($To -eq 'gguf' -and -not $Model) { throw '-To gguf needs -Model <path of shard 1>' }
$ErrorActionPreference = 'Stop'
$serve = $PSScriptRoot
$logs = Join-Path $serve 'logs'
$py = 'C:\Program Files\Python311\python.exe'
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
    # Hold the watchdog off the front door while this restarts it: on 2026-11-08 02:25 the watchdog saw the door down
    # 2 s after serve_fn stopped it (GLM already healthy), relaunched it, serve_fn's own start then lost the port and
    # threw, and the agents were never repointed. The flag comes back even if the start fails.
    $flag = Join-Path $logs 'watchdog.expect_up'
    Remove-Item $flag -ErrorAction SilentlyContinue
    try { & (Join-Path $serve 'serve_fn.ps1') -Port 8310 -Config $f | ForEach-Object { Write-SwitchLog $_ } }
    finally { 'up' | Set-Content $flag }
}

Remove-Item (Join-Path $logs 'brain_faie2.expect_up'), (Join-Path $logs 'brain_sparse.expect_up') -ErrorAction SilentlyContinue
Stop-Port 8311 '*fn_server.py*'
Stop-Port 8300 '*faie2_server.py*'
& (Join-Path $serve 'serve_ds4.ps1') -Stop | ForEach-Object { Write-SwitchLog $_ }
& (Join-Path $serve 'serve_glm.ps1') -Stop | ForEach-Object { Write-SwitchLog $_ }
& (Join-Path $serve 'serve_gguf.ps1') -Stop | ForEach-Object { Write-SwitchLog $_ }
Start-Sleep 5
Write-SwitchLog "cards empty: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
& (Join-Path $serve 'gpu_guard.ps1') -Who "switch:$To" | ForEach-Object { Write-SwitchLog $_ }
if ($LASTEXITCODE -ne 0) { throw 'GPU guard refused: a foreign process holds VRAM (serve\logs\gpu_guard.log); nothing was started' }
if ($To -eq 'deepseek') {
    & (Join-Path $serve 'serve_ds4.ps1') -Port 8315 | ForEach-Object { Write-SwitchLog $_ }
    if (-not (Wait-Healthy 8315 240)) { throw 'FAIE DeepSeek did not become healthy' }
    Set-FrontDefault 'deepseek'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'deepseek-v4.1-flash' 65536 --make-default | ForEach-Object { Write-SwitchLog $_ }
    if ($LASTEXITCODE -ne 0) { throw 'DeepSeek agent configuration failed' }
} elseif ($To -eq 'gguf') {
    $m = if ($To -eq 'deepseek') { $DEEPSEEK } else { $Model }
    $alias = if ($To -eq 'deepseek') { 'deepseek-v4.1-flash' } else { '' }
    & (Join-Path $serve 'serve_gguf.ps1') -Model $m -Alias $alias -Ctx $GgufCtx | ForEach-Object { Write-SwitchLog $_ }
    Set-FrontDefault $To
    Write-SwitchLog "agents not repointed: they keep their model id; ask :8310 for '$(if ($alias) { $alias } else { 'gguf' })'"
} elseif ($To -eq 'glm') {
    'core' | Set-Content (Join-Path $logs 'glm_engine')
    & (Join-Path $serve 'serve_glm.ps1') -Port 8312 | ForEach-Object { Write-SwitchLog $_ }
    Set-FrontDefault 'glm'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'glm-5.3-flash' 262144 --make-default | ForEach-Object { Write-SwitchLog $_ }
} elseif ($To -eq 'flashnext') {
    'two' | Set-Content (Join-Path $logs 'sparse_mode')
    & (Join-Path $serve 'serve_sparse.ps1') -Ctx $Ctx | ForEach-Object { Write-SwitchLog $_ }
    if (-not (Wait-Healthy 8311 420)) { throw 'Flash-Next did not become healthy; see serve\logs\sparse_server.err.log' }
    'up' | Set-Content (Join-Path $logs 'brain_sparse.expect_up')
    Set-FrontDefault 'faie2fn'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'qwen3.8-flash-next-faie2fn' $Ctx | ForEach-Object { Write-SwitchLog $_ }
} else {
    'one' | Set-Content (Join-Path $logs 'sparse_mode')
    $denseCtx = if ($Lanes -gt 1) { 2048 } else { 65536 }
    & (Join-Path $serve 'serve_faie2.ps1') -Gpu 1 -Lanes $Lanes -Ctx $denseCtx | ForEach-Object { Write-SwitchLog $_ }
    'up' | Set-Content (Join-Path $logs 'brain_faie2.expect_up')
    & (Join-Path $serve 'serve_sparse.ps1') -Gpu 0 | ForEach-Object { Write-SwitchLog $_ }
    if (-not (Wait-Healthy 8311 420)) { throw 'Flash-Next did not become healthy' }
    'up' | Set-Content (Join-Path $logs 'brain_sparse.expect_up')
    Set-FrontDefault 'faie2'
    & $py 'E:\ABU\FAIE2\learning\point_agents.py' 'qwen3.8-27b-faie2' $denseCtx | ForEach-Object { Write-SwitchLog $_ }
}
Write-SwitchLog "cards now: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
