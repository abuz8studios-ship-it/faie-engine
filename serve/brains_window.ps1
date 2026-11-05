# Multi-brain proof in a GPU window: two FAIE brains at once, each on its own card and port, behind a front door.
# Run ONLY with the cards empty (FAIE-GLM stopped by its owner), inside the exclusive lock:
#   & E:\ABU\FAIE2\engine\glm\gpu_excl.ps1 -Owner universal -Body { & E:\ABU\FAIE2\serve\brains_window.ps1 }
# Starts qwen3.8-27b-faie2 (faie2_server.py, GPU0, :8300) and qwen3.8-flash-next-faie2fn (fn_server.py one card,
# GPU1, :8311), a front door on :8319 (fn_backends.brains.json), asks each brain one question THROUGH the door, logs
# everything to serve\logs\brains_window_<stamp>.log, then stops only the processes it started. Never touches :8310,
# :8312, faie_glm2.exe or serve_glm.ps1. -Keep leaves the two brains up (the caller stops them).
# -Front: instead of a test door, restart the real front door :8310 with fn_backends.brains.json (serve_fn.ps1, which
# stops only its own pidfile process) once both brains are up, and prove the two brains through :8310. :8310 stays up.
param([switch] $Keep, [int] $Door = 8319, [switch] $Front, [int] $DenseGpu = 1, [int] $SparseGpu = 0)
if ($DenseGpu -eq $SparseGpu) { throw "FAIE brains require distinct physical GPU assignments" }
if ($Front) { $Door = 8310 }
$ErrorActionPreference = 'Stop'
$py = 'C:\Program Files\Python311\python.exe'
$serve = $PSScriptRoot
$logs = Join-Path $serve 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$log = Join-Path $logs "brains_window_$stamp.log"
function L($m) { $l = "$(Get-Date -Format HH:mm:ss) $m"; $l; Add-Content $log $l }
function Uuid($i) { (nvidia-smi --query-gpu=index,uuid --format=csv,noheader | Where-Object { $_ -match "^$i," }).Split(',')[1].Trim() }
function Up($port, $sec) {
    $t = Get-Date
    while (((Get-Date) - $t).TotalSeconds -lt $sec) {
        # curl.exe, not Invoke-WebRequest/RestMethod (they hung on kept-alive connections in PS 5.1, serve_fn.ps1)
        if ((curl.exe -s -m 3 "http://127.0.0.1:$port/health" 2>$null) -match '"status":\s*"ok"') { return $true }
        Start-Sleep 3
    }
    return $false
}
foreach ($p in @(8300, 8311) + $(if ($Front) { @() } else { @($Door) })) {
    if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { throw "port $p busy" }
}
L "cards before: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
$started = @()
$proofComplete = $false
try {
    $env:CUDA_VISIBLE_DEVICES = Uuid $DenseGpu
    $a = Start-Process $py -ArgumentList @("$serve\faie2_server.py", '--port', '8300', '--alias', 'qwen3.8-27b-faie2') `
        -RedirectStandardOutput "$logs\bw_faie2_$stamp.out.log" -RedirectStandardError "$logs\bw_faie2_$stamp.err.log" -PassThru -WindowStyle Hidden
    $started += $a
    $env:CUDA_VISIBLE_DEVICES = Uuid $SparseGpu
    # fn.py interprets FN_ONE_CARD as a physical selector and overwrites CUDA_VISIBLE_DEVICES.
    $env:FN_ONE_CARD = Uuid $SparseGpu
    $oneCardConfig = Get-Content -LiteralPath "$serve\fn_backends.onecard.json" -Raw | ConvertFrom-Json
    $oneCardConfig.backends[0].one_card = $env:FN_ONE_CARD
    $oneCardPath = Join-Path $logs "bw_onecard_$stamp.json"
    [IO.File]::WriteAllText($oneCardPath, ($oneCardConfig | ConvertTo-Json -Depth 10))
    $b = Start-Process $py -ArgumentList @("$serve\fn_server.py", '--port', '8311', '--brains', 'none', '--config', $oneCardPath) `
        -RedirectStandardOutput "$logs\bw_fn_$stamp.out.log" -RedirectStandardError "$logs\bw_fn_$stamp.err.log" -PassThru -WindowStyle Hidden
    $started += $b
    Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:FN_ONE_CARD -ErrorAction SilentlyContinue
    L "faie2 pid $($a.Id) (GPU$DenseGpu :8300), fn pid $($b.Id) (GPU$SparseGpu :8311)"
    if (-not (Up 8300 600) -or -not (Up 8311 900)) { throw "FAIE brains did not become healthy" }
    L "both FAIE brains healthy"
    if ($Front) {
        # Use the existing front's owning launcher to stop it and its expectation flag.
        Remove-Item -LiteralPath (Join-Path $logs 'watchdog.expect_up') -ErrorAction SilentlyContinue
        & (Join-Path $serve 'serve_fn.ps1') -Stop
    }
    $d = Start-Process $py -ArgumentList @("$serve\fn_server.py", '--port', "$Door", '--config', "$serve\fn_backends.brains.json") `
        -RedirectStandardOutput "$logs\bw_door_$stamp.out.log" -RedirectStandardError "$logs\bw_door_$stamp.err.log" -PassThru -WindowStyle Hidden
    $started += $d
    if ($Front) {
        $d.Id | Set-Content (Join-Path $logs 'fn_server.pid')
        'up' | Set-Content (Join-Path $logs 'watchdog.expect_up')
    }
    L "door up: $(Up $Door 60)"
    L "cards with two brains: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
    $m = (curl.exe -s -m 30 "http://127.0.0.1:$Door/v1/models") -join '' | ConvertFrom-Json
    L "loaded via door: $(($m.data | Where-Object loaded | ForEach-Object id) -join ', ')"
    foreach ($id in 'qwen3.8-27b-faie2', 'qwen3.8-flash-next-faie2fn') {
        $body = @{ model = $id; max_tokens = 48; messages = @(@{ role = 'user'; content = 'What is the capital of Jordan? One sentence.' });
                   chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
        $t = Get-Date
        $bf = Join-Path $logs "bw_req_$stamp.json"
        [IO.File]::WriteAllText($bf, $body)
        $r = (curl.exe -s -m 600 -H 'Content-Type: application/json' --data-binary "@$bf" "http://127.0.0.1:$Door/v1/chat/completions") -join '' | ConvertFrom-Json
        if ($r.error -or -not $r.choices -or $r.usage.completion_tokens -lt 1) { throw "$id did not answer successfully" }
        L ("{0} -> model={1} '{2}' ({3} tok, {4:n1} s)" -f $id, $r.model, ($r.choices[0].message.content -replace "\s+", ' '), $r.usage.completion_tokens, ((Get-Date) - $t).TotalSeconds)
    }
    $proofComplete = $true
} finally {
    Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:FN_ONE_CARD -ErrorAction SilentlyContinue
    $own = if ($Keep -and $proofComplete) { @() } else { $started | Where-Object { -not $Front -or -not $d -or $_.Id -ne $d.Id } }
    foreach ($p in $own) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force; L "stopped pid $($p.Id)" } }
    Start-Sleep 3
    L "cards after: $((nvidia-smi --query-gpu=index,memory.used --format=csv,noheader) -join ' | ')"
}
