# Start Flash-Next on :8311 behind the :8310 front. Logs: serve\logs\sparse_server.*.log
# logs\sparse_mode says which: 'two' (both GPUs, full speed, nothing else fits on the cards) or 'one' (one GPU, about 30 tok/s).
# The watchdog runs this with no arguments, so the mode file decides what a revive brings back.
param([int] $Port = 8311, [int] $Gpu = 0, [int] $Ctx = 0)
$logs = Join-Path $PSScriptRoot 'logs'
$pidFile = Join-Path $logs 'sparse_server.pid'
$modeFile = Join-Path $logs 'sparse_mode'
$mode = if (Test-Path $modeFile) { (Get-Content $modeFile -Raw).Trim() } else { 'two' }
if (Test-Path $pidFile) {
    $old = Get-CimInstance Win32_Process -Filter "ProcessId = $([int](Get-Content $pidFile))" -ErrorAction SilentlyContinue
    if ($old -and $old.Name -like 'python*' -and $old.CommandLine -like '*fn_server.py*--port 8311*') { Stop-Process -Id $old.ProcessId -Force; Start-Sleep 3 }
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "port $Port busy" }
Remove-Item Env:FN_ONE_CARD, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
if ($mode -eq 'one') {
    # fn.py treats FN_ONE_CARD as the physical selector and overwrites CUDA_VISIBLE_DEVICES, so both must name the same card.
    $uuid = (nvidia-smi --query-gpu=index,uuid --format=csv,noheader | Where-Object { $_ -match "^$Gpu," }).Split(',')[1].Trim()
    $config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'fn_backends.onecard.json') -Raw | ConvertFrom-Json
    $config.backends[0].one_card = $uuid
    $env:CUDA_VISIBLE_DEVICES = $uuid
    $env:FN_ONE_CARD = $uuid
} else {
    $config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'fn_backends.twocard.json') -Raw | ConvertFrom-Json
    if ($Ctx -gt 0) { $config.backends[0].ctx = $Ctx }
}
$live = Join-Path $logs 'sparse.live.json'
[IO.File]::WriteAllText($live, ($config | ConvertTo-Json -Depth 10))
$p = Start-Process -FilePath 'C:\Program Files\Python311\python.exe' `
    -ArgumentList @((Join-Path $PSScriptRoot 'fn_server.py'), '--port', "$Port", '--brains', 'none', '--config', $live) `
    -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'sparse_server.out.log') -RedirectStandardError (Join-Path $logs 'sparse_server.err.log')
$p.Id | Set-Content $pidFile
"started pid=$($p.Id) port=$Port mode=$mode"
