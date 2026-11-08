# Any-GGUF brain: llama.cpp's llama-server b11960 on 127.0.0.1:8314, both cards, behind the FAIE front door (:8310).
# Ordered 2026-11-07 (agent-orders\INBOX\claude_chat_to_claude_code_faie_universal_2026-11-07.md, step 2); Ahmad chose
# "the order wins" over the test-ours-only rule for this backend. Its numbers are llama.cpp's, never FAIE's.
#
#   .\serve_gguf.ps1 -Model <shard 1 .gguf> [-Alias name] [-Ctx 32768] [-Port 8314] [-Extra '--flag','value']
#   .\serve_gguf.ps1            # no -Model: start the last model again (logs\gguf_last.json); the watchdog uses this
#   .\serve_gguf.ps1 -Stop
# Pictures (2026-11-08): a vision tower (mmproj*.gguf, F16/BF16 first) in the model's folder loads with it, so the brain
# reads image_url parts; -NoVision or an --mmproj already in -Extra leaves that alone.
# Logs: serve\logs\gguf_server.*.log ; PID: serve\logs\gguf_server.pid
param([string] $Model = '', [string] $Alias = '', [int] $Ctx = 32768, [int] $Port = 8314, [string[]] $Extra = @(),
      [int] $BootSec = 1800, [switch] $Stop, [switch] $NoVision)
$ErrorActionPreference = 'Stop'
$logs = Join-Path $PSScriptRoot 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$pidFile = Join-Path $logs 'gguf_server.pid'
$lastFile = Join-Path $logs 'gguf_last.json'
$RT = 'E:\ABU\MODELS\runtime\llama-b11960-cuda13\llama-server.exe'

function Stop-Own {
    if (-not (Test-Path $pidFile)) { return }
    $old = [int] (Get-Content $pidFile)
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $old" -ErrorAction SilentlyContinue
    if ($p -and $p.Name -like 'llama-server*' -and $p.CommandLine -match "--port\s+$Port\b") {
        Stop-Process -Id $old -Force
        Start-Sleep 3
        "stopped llama-server pid=$old"
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

if ($Stop) { Remove-Item (Join-Path $logs 'brain_gguf.expect_up') -ErrorAction SilentlyContinue; Stop-Own; return }

if (-not $Model) {
    if (-not (Test-Path $lastFile)) { throw 'no -Model and no logs\gguf_last.json' }
    $last = Get-Content $lastFile -Raw | ConvertFrom-Json
    $Model = $last.model; $Alias = $last.alias; $Ctx = [int] $last.ctx; $Extra = @($last.extra | Where-Object { $_ })
}
if (-not (Test-Path -LiteralPath $Model)) { throw "model not found: $Model" }
if (-not $Alias) { $Alias = ([IO.Path]::GetFileNameWithoutExtension($Model) -replace '-\d{5}-of-\d{5}$', '') }
if (-not $NoVision -and -not ($Extra -contains '--mmproj')) {
    $mm = Get-ChildItem -LiteralPath (Split-Path -LiteralPath $Model) -Filter 'mmproj*.gguf' -File -ErrorAction SilentlyContinue |
        Sort-Object @{ e = { $_.Name -notmatch 'BF16|F16' } }, Name | Select-Object -First 1
    if ($mm) { $Extra = @($Extra) + @('--mmproj', $mm.FullName); "vision tower: $($mm.Name)" }
}

Stop-Own
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) { throw "port $Port is in use by pid $($listener.OwningProcess)" }

& (Join-Path $PSScriptRoot 'gpu_guard.ps1') -Who "gguf:$Alias" | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'GPU guard refused the boot: a foreign process holds VRAM (serve\logs\gpu_guard.log)' }

[ordered] @{ model = $Model; alias = $Alias; ctx = $Ctx; extra = $Extra; written = (Get-Date -Format o) } |
    ConvertTo-Json | Set-Content $lastFile

$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
foreach ($n in @('gguf_server.out.log', 'gguf_server.err.log')) {
    $f = Join-Path $logs $n
    if ((Test-Path $f) -and ((Get-Item $f).Length -gt 0)) { Move-Item $f (Join-Path $logs ($n -replace '\.log$', ".$stamp.log")) }
}
# --fit on places what does not fit in the two cards' VRAM on the CPU; one slot, so a measured tok/s is one request's.
# No -ngl: a user-set -ngl makes --fit abort ("n_gpu_layers already set by user"), 2026-11-07 22:47 first DeepSeek try.
$a = @('-m', $Model, '--host', '127.0.0.1', '--port', "$Port", '--fit', 'on', '-c', "$Ctx", '-np', '1',
       '--alias', "$Alias,gguf", '--jinja', '--metrics') + $Extra
$p = Start-Process -FilePath $RT -ArgumentList $a -WorkingDirectory (Split-Path $RT) -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'gguf_server.out.log') -RedirectStandardError (Join-Path $logs 'gguf_server.err.log')
$p.Id | Set-Content $pidFile
$t0 = Get-Date
while (((Get-Date) - $t0).TotalSeconds -lt $BootSec) {
    Start-Sleep 5
    if ((curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null) -match '"status"\s*:\s*"ok"') {
        'up' | Set-Content (Join-Path $logs 'brain_gguf.expect_up')
        "GGUF up on :$Port pid=$($p.Id) alias=$Alias in $([int] ((Get-Date) - $t0).TotalSeconds) s"
        return
    }
    if ($p.HasExited) {
        Get-Content (Join-Path $logs 'gguf_server.err.log') -Tail 25
        throw "llama-server exited with code $($p.ExitCode) during boot; see serve\logs\gguf_server.err.log"
    }
}
throw "llama-server did not answer /health within $BootSec s"
