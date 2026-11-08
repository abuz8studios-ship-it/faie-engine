# Serve GLM-5.3-Flash Q3_K_M (llama.cpp b11960) on 127.0.0.1:8312 behind the FAIE front door.
# Usage: .\serve_glm.ps1 [-Port 8312] [-Ngl 4] [-Ctx 4096] [-Threads 16] [-NoVision] [-Stop]
# Logs: serve\logs\glm_server.*.log ; PID: serve\logs\glm_server.pid
# The model runs from the surgically repaired shards (Q3_K_M_fixed, arch glm5-next)
# plus the mmproj with the official swiglu_clamp + pixel bounds. See derive_glm.ps1.
# -Layout auto (default) follows serve\logs\mode: 'glm' -> hybrid (the whole box for GLM), else carrier (-Ngl N
# beside FN). See product/13_GLM_30.md for the measurements behind the hybrid layout.
param([int] $Port = 8312, [int] $Ngl = 4, [int] $Ctx = 4096, [int] $Threads = 16, [switch] $NoVision, [switch] $Stop,
      [ValidateSet('auto', 'hybrid', 'carrier')] [string] $Layout = 'auto',
      [ValidateSet('auto', 'llamacpp', 'maya')] [string] $Engine = 'auto',
      [string[]] $Extra = @())  # extra llama-server args, appended last
# -Engine auto follows serve\logs\glm_engine ('maya' or 'llamacpp', default llamacpp). Maya (Project Maya v1.1.46,
# MIT, reference\project-maya) serves GLM mode only, on the same port: measured 2026-11-01 on fresh prompts, two runs,
# 21.95 / 21.50 tok/s against llama.cpp hybrid's 13.79 / 14.57 (bench\engine_fresh.py, bench\runs\fresh_*).
$ErrorActionPreference = 'Stop'
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $logs 'glm_server.pid'
$expectFile = Join-Path $logs 'glm.expect_up'
$engineFile = Join-Path $logs 'glm_engine'
$MAYA = 'E:\ABU\FAIE2\reference\project-maya'
$MAYA_CFG = Join-Path $MAYA 'maya-uncensored-q3_k_m.json'
$RT = 'E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-server.exe'
$MODEL = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed\GLM-5.3-Flash-Uncensored-Q3_K_M-00001-of-00004.gguf'
$MMPROJ = 'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\mmproj-GLM-5.3-Flash-Uncensored-F16-ready.gguf'

function Stop-Own {
    if (-not (Test-Path $pidFile)) { return }
    $old = [int] (Get-Content $pidFile)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $old" -ErrorAction SilentlyContinue
    if ($p -and $p.Name -like 'llama-server*') {
        Stop-Process -Id $old -Force
        Start-Sleep 3
        "stopped pid=$old"
    } elseif ($p -and $p.Name -like 'python*' -and $p.CommandLine -match 'maya\.py|faie_glm_server\.py') {
        taskkill.exe /PID $old /T /F | Out-Null   # the whole tree: the venv launcher, maya.py and its maya.exe engine
        Start-Sleep 5
        "stopped GLM server tree pid=$old ($(if ($p.CommandLine -match 'faie_glm_server') { 'FAIE' } else { 'maya' }))"
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

$guard = $null
$until = (Get-Date).AddSeconds(930)
while (-not $guard) {
    try { $guard = [IO.File]::Open((Join-Path $logs 'glm_lifecycle.lock'), 'OpenOrCreate', 'ReadWrite', 'None') }
    catch { if ((Get-Date) -gt $until) { throw 'FAIE lifecycle lock timed out' }; Start-Sleep 1 }
}
try {
if ($Stop) { Remove-Item $expectFile -ErrorAction SilentlyContinue; Stop-Own; return }
# Ahmad's order 2026-11-03: FAIE only. llama.cpp and Maya stay on disk as study material and are never served; every
# parameter below that only fed them is ignored. GLM = faie_glm_server.py over engine\glm\faie_glm2.exe --serve.
# Backup of the pre-order script: serve_glm.ps1.bak_20261103_maya
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) {
    $existing = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
    if ($existing.CommandLine -notmatch 'faie_glm_server\.py|maya\.py') { throw "port $Port belongs to another program" }
    # Adopt the existing FAIE front instead of killing a concurrent starter's process.
    $existing.ProcessId | Set-Content $pidFile
    'up' | Set-Content $expectFile
    "FAIE already listening on $Port pid=$($existing.ProcessId)"
    return
}
# GPU guard (2026-11-07): never boot onto a card a foreign process holds; the 11-06/11-07 boot failures were exactly that.
& (Join-Path $PSScriptRoot 'gpu_guard.ps1') -Who glm | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'GPU guard refused the GLM boot: a foreign process holds VRAM (serve\logs\gpu_guard.log)' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
foreach ($name in @('glm_server.out.log','glm_server.err.log')) {
    $priorLog = Join-Path $logs $name
    if (Test-Path -LiteralPath $priorLog) { Move-Item -LiteralPath $priorLog -Destination "$priorLog.$stamp" }
}
$useCore = (Test-Path $engineFile) -and ((Get-Content $engineFile -Raw).Trim() -eq 'core')
$glmPy = if ($useCore) { 'E:\ABU\FAIE2\reference\project-maya\.venv\Scripts\python.exe' } else { 'C:\Program Files\Python311\python.exe' }
$glmArgs = if ($useCore) { @('E:\ABU\FAIE2\engine\core\maya.py', '--config', (Join-Path $PSScriptRoot 'glm_core.json'), '--port', "$Port") } else { @((Join-Path $PSScriptRoot 'faie_glm_server.py'), '--port', "$Port") }
$glmCwd = if ($useCore) { 'E:\ABU\FAIE2\engine\core' } else { $PSScriptRoot }
$p = Start-Process -FilePath $glmPy `
    -ArgumentList $glmArgs -WorkingDirectory $glmCwd `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'glm_server.out.log') -RedirectStandardError (Join-Path $logs 'glm_server.err.log')
$p.Id | Set-Content $pidFile
'up' | Set-Content $expectFile
$deadline = (Get-Date).AddSeconds(900)
while ((Get-Date) -lt $deadline) {
    Start-Sleep 5
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    if ($h -match '"status"\s*:\s*"ok"') { "GLM (FAIE) up on ${Port} pid=$($p.Id)"; return }
    if (-not (Get-CimInstance Win32_Process -Filter "ProcessId = $($p.Id)" -ErrorAction SilentlyContinue)) {
        throw "FAIE-GLM died during boot; see glm_server.err.log / glm_server.out.log"
    }
}
throw "GLM (FAIE) did not answer /health within 900s"

} finally { $guard.Dispose() }
