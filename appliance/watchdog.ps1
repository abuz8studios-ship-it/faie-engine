# FAIE2 watchdog: probes /health every 10 s; revives a dead engine within 30 s.
# Stage 2 (2026-10-31): also adopts the GLM backend (:8312) with the same
# kill-detect-revive guard. GLM has its own expect flag + banner; the FN
# logic is untouched.
# Usage: powershell -File watchdog.ps1 [-Port 8310] [-Root E:\ABU\FAIE2] [-Config fn_backends.glm.json] [-GlmPort 8312] [-NoGlm] [-GlmOnly] [-Once]
# Runs unelevated; the ENGINE must therefore run unelevated too (else Stop/Start
# cannot touch it -- see HANDOFF: fn_stop.cmd then FAIE2 start).
# -Config: backends JSON revives boot with (default: the GLM arena config, same as FAIE2.cmd).
# -GlmOnly: manage GLM only (kill-proof testing without touching the FN loop).
param([int]$Port = 8310, [string]$Root = '', [string]$Config = 'fn_backends.brains.json',
      [int]$GlmPort = 8312, [int]$GlmNgl = 2, [int]$GlmCtx = 2048,
      [switch]$NoGlm, [switch]$GlmOnly, [switch]$Once)
$ErrorActionPreference = 'Continue'
if (-not $Root) { $Root = Split-Path $PSScriptRoot -Parent }
$logs = Join-Path $Root 'serve\logs'
$flagUp = Join-Path $logs 'watchdog.expect_up'
$banner = Join-Path $logs 'watchdog.banner'
$log = Join-Path $logs 'watchdog.log'
$glmFlag = Join-Path $logs 'glm.expect_up'
$glmBanner = Join-Path $logs 'watchdog.glm.banner'
$glmPid = Join-Path $logs 'glm_server.pid'

function Say($m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    Add-Content $log $line
    Write-Output $line
}

function InGlmMode {
    # serve\logs\mode = 'glm': GLM owns the whole box (hybrid layout); anything else = FN mode (2026-11-01)
    $m = Join-Path $logs 'mode'
    return ((Test-Path $m) -and ((Get-Content $m -Raw).Trim() -eq 'glm'))
}

function Healthy {
    $h = curl.exe -s -m 3 "http://127.0.0.1:$Port/health" 2>$null
    return ($h -match '"status":\s*"ok"')
}

function Booting {
    # A live pidfile process younger than 180 s = a start in progress,
    # not a death. Without this, a manual FAIE2 start races Revive, which
    # kills the booting server (observed 2026-10-30: false "server exited").
    $pf = Join-Path $logs 'fn_server.pid'
    if (-not (Test-Path $pf)) { return $false }
    try { $p = Get-Process -Id ([int](Get-Content $pf)) -ErrorAction Stop }
    catch { return $false }
    return ((Get-Date) - $p.StartTime).TotalSeconds -lt 180
}

function Revive {
    # v2 (2026-10-30): never block on the launcher process itself. Fire
    # serve_fn.ps1 detached, then poll /health HERE with our own deadline.
    # (v1's `&`-wait never returned control on this box, twice observed:
    # relaunch succeeded but no post-relaunch line ever logged.)
    $t0 = Get-Date
    Say "DOWN detected -> relaunching engine"
    "DOWN $(Get-Date -Format o) -- relaunching" | Set-Content $banner
    $cfgArg = @()
    $cfg = if (InGlmMode) { 'fn_backends.brains.json' } else { $Config }   # GLM mode: multi-brain front door (GLM default; faie2 :8300 / FN :8311 when loaded; serve\BRAINS.md). Was glmfast.json until 2026-11-03
    if ($cfg) {
        $cfgPath = if ([System.IO.Path]::IsPathRooted($cfg)) { $cfg } else { Join-Path $Root "serve\$cfg" }
        $cfgArg = @('-Config', $cfgPath)
    }
    Start-Process powershell -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        (Join-Path $Root 'serve\serve_fn.ps1'), '-Port', "$Port") + $cfgArg) -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(600)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 2
        if (Healthy) { break }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (Healthy) {
        Say ("REVIVED in {0:N0}s" -f $dt)
        "OK $(Get-Date -Format o) -- revived in {0:N0}s" -f $dt | Set-Content $banner
        return $true
    }
    Say "RELAUNCH FAILED after 600 s (see serve\\logs\\fn_server.err.log)"
    "FAIL $(Get-Date -Format o) -- relaunch did not serve" | Set-Content $banner
    return $false
}

function HealthyGlm {
    $h = curl.exe -s -m 3 "http://127.0.0.1:$GlmPort/health" 2>$null
    return ($h -match '"status":\s*"ok"')
}

function BootingGlm {
    # GLM boots slower (143 GB mmap + warmup): 300 s guard.
    if (-not (Test-Path $glmPid)) { return $false }
    try { $p = Get-Process -Id ([int](Get-Content $glmPid)) -ErrorAction Stop }
    catch { return $false }
    return ((Get-Date) - $p.StartTime).TotalSeconds -lt 300
}

function ReviveGlm {
    # A prior health probe may have completed after the owner deliberately stopped GLM.
    if (-not (Test-Path $glmFlag) -or (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock'))) { return $false }
    $t0 = Get-Date
    Say "GLM DOWN detected -> relaunching FAIE-GLM"
    "GLM DOWN $(Get-Date -Format o) -- relaunching" | Set-Content $glmBanner
    $glmArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Root 'serve\serve_glm.ps1'), '-Port', "$GlmPort")
    if (-not (InGlmMode)) { $glmArgs += @('-Ngl', "$GlmNgl", '-Ctx', "$GlmCtx") }   # GLM mode: serve_glm picks hybrid
    Start-Process powershell -ArgumentList $glmArgs -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(900)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 5
        if (HealthyGlm) { break }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    if (HealthyGlm) {
        Say ("GLM REVIVED in {0:N0}s" -f $dt)
        "GLM OK $(Get-Date -Format o) -- revived in {0:N0}s" -f $dt | Set-Content $glmBanner
        return $true
    }
    Say "GLM RELAUNCH FAILED after 900 s (see serve\\logs\\glm_server.err.log)"
    "GLM FAIL $(Get-Date -Format o) -- relaunch did not serve" | Set-Content $glmBanner
    return $false
}

# Each brain behind the front door has its own expect flag. A deliberate GPU window removes the flag or holds the lock.
$brains = @(
    @{ Name = 'faie2';  Port = 8300; Launcher = (Join-Path $Root 'serve\serve_faie2.ps1'); Grace = 180 },
    @{ Name = 'sparse'; Port = 8311; Launcher = (Join-Path $Root 'serve\serve_sparse.ps1'); Grace = 420 },
    @{ Name = 'evolve'; Port = 8320; Launcher = 'C:\Users\wirec\Documents\Codex\2026-11-03\use-weight-space-programming-to-make\outputs\qwen-evolution\Start-Evolution.ps1'; Grace = 60; Extra = @('-NoBrowser') }
)
$brainMiss = @{}
$brainStart = @{}

function SuperviseBrains {
    foreach ($b in $brains) {
        if (-not (Test-Path (Join-Path $logs "brain_$($b.Name).expect_up"))) { $brainMiss[$b.Name] = 0; continue }
        if (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock')) { continue }
        $h = curl.exe -s -m 3 "http://127.0.0.1:$($b.Port)/health" 2>$null
        if ($h -match '"status":\s*"ok"') {
            if ($brainStart.ContainsKey($b.Name)) {
                Say ("BRAIN {0} REVIVED in {1:N0}s" -f $b.Name, ((Get-Date) - $brainStart[$b.Name]).TotalSeconds)
                $brainStart.Remove($b.Name)
            }
            $brainMiss[$b.Name] = 0
            continue
        }
        if ($brainStart.ContainsKey($b.Name) -and ((Get-Date) - $brainStart[$b.Name]).TotalSeconds -lt $b.Grace) { continue }
        $brainMiss[$b.Name] = [int] $brainMiss[$b.Name] + 1
        if ($brainMiss[$b.Name] -lt 3) { continue }
        Say "BRAIN $($b.Name) DOWN on :$($b.Port) -> relaunching"
        $brainStart[$b.Name] = Get-Date
        $brainMiss[$b.Name] = 0
        Start-Process powershell -WindowStyle Hidden -ArgumentList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $b.Launcher) + @($b.Extra | Where-Object { $_ }))
    }
}

if (-not (Test-Path $flagUp)) {
    Say "expect_up flag absent -> engine intentionally down, watching only"
}
do {
    if (-not $GlmOnly) {
        SuperviseBrains
        $expected = Test-Path $flagUp
        if ($expected -and -not (Healthy) -and -not (Booting)) {
            [void](Revive)
        } elseif ($expected) {
            $pidNow = Get-Content (Join-Path $logs 'fn_server.pid') -ErrorAction SilentlyContinue
            "OK $(Get-Date -Format o) -- pid=$pidNow" | Set-Content $banner
        }
    }
    if (-not $NoGlm) {
        $glmExpected = Test-Path $glmFlag
        if ($glmExpected -and -not (Test-Path (Join-Path $Root 'engine\glm\GPU_EXCLUSIVE.lock')) -and -not (HealthyGlm) -and -not (BootingGlm)) {
            [void](ReviveGlm)
        } elseif ($glmExpected) {
            $glmPidNow = Get-Content $glmPid -ErrorAction SilentlyContinue
            "GLM OK $(Get-Date -Format o) -- pid=$glmPidNow" | Set-Content $glmBanner
        }
    }
    if ($Once) { break }
    Start-Sleep 10
} while ($true)
